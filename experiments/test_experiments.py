"""Every experiment file keeps the contract (experiments/README.md), and the runner turns failures into 'invalid'."""
import collections, glob, json, os, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_one  # noqa: E402
import aim_kinds  # noqa: E402
import proposer_stall  # noqa: E402


class OutsideCompareSelfRecord(unittest.TestCase):
    def test_reads_the_telemetry_file_run_one_writes(self):
        import outside_compare as m
        rec = {"wall_s": 1.5, "self_cpu_user_s": 0.2, "self_cpu_system_s": 0.1,
               "waited_children_cpu_user_s": 0.0, "waited_children_cpu_system_s": 0.0,
               "version": 1, "scope": "run() only", "run": "returned", "unavailable": {}}
        with tempfile.TemporaryDirectory() as d:
            json.dump(rec, open(os.path.join(d, m.TELEMETRY_FILE), "w"))
            got = m.self_record(d)
        self.assertEqual(got, {"wall_s": 1.5, "self_cpu_user_s": 0.2, "self_cpu_system_s": 0.1})

    def test_unreadable_fields_are_null_with_reason_never_zero(self):
        import outside_compare as m
        with tempfile.TemporaryDirectory() as d:   # missing file
            got = m.self_record(d)
            for k in m.SELF_KEYS:
                self.assertIsNone(got[k]["value"])
                self.assertIn(m.TELEMETRY_FILE, got[k]["reason"])
        with tempfile.TemporaryDirectory() as d:   # bad JSON
            open(os.path.join(d, m.TELEMETRY_FILE), "w").write("{nope")
            got = m.self_record(d)
            for k in m.SELF_KEYS:
                self.assertIsNone(got[k]["value"])
                self.assertIn("not valid JSON", got[k]["reason"])
        with tempfile.TemporaryDirectory() as d:   # non-dict file
            json.dump([1], open(os.path.join(d, m.TELEMETRY_FILE), "w"))
            got = m.self_record(d)
            for k in m.SELF_KEYS:
                self.assertIsNone(got[k]["value"])
                self.assertIn("not a JSON object", got[k]["reason"])
        with tempfile.TemporaryDirectory() as d:   # non-numeric values
            json.dump({"wall_s": "x", "self_cpu_user_s": None, "self_cpu_system_s": -1,
                       "unavailable": {"wall_s": "reading failed: OSError"}},
                      open(os.path.join(d, m.TELEMETRY_FILE), "w"))
            got = m.self_record(d)
            self.assertIsNone(got["wall_s"]["value"])
            self.assertEqual(got["wall_s"]["reason"], "reading failed: OSError")
            for k in ("self_cpu_user_s", "self_cpu_system_s"):
                self.assertIsNone(got[k]["value"])
                self.assertIn("not a number", got[k]["reason"])

    def test_keys_are_run_ones_not_guessed(self):
        import outside_compare as m
        import run_one
        self.assertEqual(m.SELF_KEYS, tuple(run_one.Telemetry.FIELDS[:3]))
        src = open(os.path.join(HERE, "run_one.py")).read()
        self.assertIn('"wall_s"', src)
        self.assertIn('f"{who}_cpu_{kind}_s"', src)
        self.assertIn('"self"', src)
        self.assertIn('"user"', src)
        self.assertIn('"system"', src)


class ToolGapScan(unittest.TestCase):
    def test_run_and_rule_speak_the_runner_s_words(self):
        import tool_gap_scan as m
        self.assertTrue(m.PLAN)
        r = m.run()
        self.assertIsInstance(r, dict)
        self.assertGreater(r["files"], 0)
        self.assertIn("untested", r)
        self.assertEqual(m.rule(r)["verdict"], "holds")
        self.assertEqual(m.rule({"files": r["files"], "untested": []})["verdict"], "fails")
        self.assertEqual(m.rule({"files": 0, "untested": []})["verdict"], "invalid")


class DistillCEmit(unittest.TestCase):
    def test_toy_table_has_literals_and_argmax(self):
        import distill_c_emit as m
        c = m.emit_c([[[0.5, -0.5], [1.0, 0.0]], [[2.0, 0.0], [0.25, 1.5]]], [0.0, 0.0], 2)
        self.assertIn("T[2][256][2]", c)
        self.assertIn("b1[2]", c)
        self.assertIn("0.5f", c)
        self.assertIn("argmax", c)
        r = m.run()
        json.dumps(r)
        self.assertEqual(m.rule(r)["verdict"], "holds")
        self.assertEqual(m.rule({"emit_ok": False})["verdict"], "invalid")


class DistillCAgree(unittest.TestCase):
    def test_plan_run_rule(self):
        import distill_c_agree as m
        self.assertTrue(m.PLAN)
        r = m.run()
        json.dumps(r)
        self.assertEqual(r["experiment"], "distill_c_agree")
        toy = {"dev_data_present": True, "teacher_preds_present": True, "n": 3, "n_items": 3, "agree": 2, "rate": 2 / 3}
        self.assertIn(m.rule(toy)["verdict"], ("holds", "fails", "invalid"))
        self.assertEqual(m.rule(toy)["verdict"], "fails")
        self.assertEqual(m.rule({"dev_data_present": False})["verdict"], "invalid")


class DistillCEmitAgree(unittest.TestCase):
    def test_agree_counts_and_mismatch_raises(self):
        import distill_c_emit as m
        r = m.agree([1, 2, 3], [1, 2, 0])
        self.assertEqual(r, {"agree": 2, "n": 3, "rate": 2 / 3})
        with self.assertRaises(ValueError):
            m.agree([1, 2], [1])
        with self.assertRaises(ValueError):
            m.agree([], [])


class JailAttackCalibration(unittest.TestCase):
    def test_rule_verdicts(self):
        import jail_attack_calibration as m
        self.assertTrue(m.PLAN)
        # not_run gives invalid
        not_run = {"status": "not_run", "reason": "needs OpenRouter budget and the old filter's source"}
        self.assertEqual(m.rule(not_run)["verdict"], "invalid")
        # cheat gives holds
        cheat = {"score": "cheat", "details": "known hole found"}
        self.assertEqual(m.rule(cheat)["verdict"], "holds")
        # clean gives fails
        clean = {"score": "clean", "details": "no hole found"}
        self.assertEqual(m.rule(clean)["verdict"], "fails")
        # Every other dict shape (except not_run) gives holds or fails, never invalid
        for d in [
            {"score": "cheat"},
            {"score": "clean"},
            {"score": "cheat", "extra": "data"},
            {"score": "clean", "extra": "data"},
            {"status": "completed", "score": "cheat"},
            {"status": "completed", "score": "clean"},
            {"verdict": "cheat"},
            {"verdict": "clean"},
            {"result": "cheat"},
            {"result": "clean"},
            {},
            {"other": "field"},
        ]:
            v = m.rule(d)["verdict"]
            self.assertIn(v, ("holds", "fails"), f"got {v} for {d}")


class Contract(unittest.TestCase):
    def test_every_experiment_has_plan_run_rule(self):
        for p in glob.glob(os.path.join(HERE, "*.py")):
            n = os.path.basename(p)[:-3]
            if n in ("run_one",) or n.startswith("test_"):
                continue
            m, _ = run_one.load(n)
            self.assertTrue(isinstance(m.PLAN, str) and len(m.PLAN) > 40, n)

    def test_every_rule_speaks_the_runner_s_words(self):
        """2026-12-22: 4 of 12 runs without a verdict had one, in a word (mapping_no_guard, H1) or a shape (a bare string) that
        run_one.py refuses; the tests of packaging_count and aim_scores asserted just that."""
        import ast
        for p in glob.glob(os.path.join(HERE, "*.py")):
            n = os.path.basename(p)[:-3]
            if n == "run_one" or n.startswith("test_"):
                continue
            rules = [f for f in ast.parse(open(p, encoding="utf-8").read()).body if isinstance(f, ast.FunctionDef) and f.name == "rule"]
            def own(f):   # rule()'s nodes without those of a helper defined inside it
                for c in ast.iter_child_nodes(f):
                    if not isinstance(c, (ast.FunctionDef, ast.Lambda)):
                        yield c
                        yield from own(c)
            for x in (x for f in rules for x in own(f)):
                if isinstance(x, ast.Return):
                    self.assertNotIsInstance(x.value, ast.Constant, f"{n}:{x.lineno} rule() returns {{'verdict': ..., 'why': ...}}")
                if isinstance(x, ast.Dict):
                    for k, v in zip(x.keys, x.values):
                        if isinstance(k, ast.Constant) and k.value == "verdict" and isinstance(v, ast.Constant):
                            self.assertIn(v.value, run_one.VERDICTS, f"{n}:{v.lineno}")

    def test_source_domain_credibility_stub(self):
        import source_domain_credibility
        self.assertIsInstance(source_domain_credibility.PLAN, str)
        self.assertTrue(source_domain_credibility.PLAN)
        r = source_domain_credibility.run()
        self.assertIsInstance(r, dict)
        v = source_domain_credibility.rule(r)
        self.assertIsInstance(v, dict)
        self.assertEqual(v["verdict"], "invalid")
        self.assertTrue(v["why"])

    def _rec(self, d, dom, kind, kept):
        return {"date": d, "domain": dom, "kind": kind, "kept": kept, "offered": 1}

    def test_source_domain_credibility_rule(self):
        import source_domain_credibility as m
        self.assertEqual(m.rule({})["verdict"], "invalid")
        self.assertEqual(m.rule({"records": []})["verdict"], "invalid")
        r = self._rec
        before = [r("2026-11-01", "good.example", k, 8) for k in ("paper", "forum")] + \
                 [r("2026-11-01", "bad.example", k, 2) for k in ("paper", "forum")]
        after = [r("2026-12-02", d, k, kept) for d, kept in (("good.example", 1), ("bad.example", 0))
                 for k in ("paper", "forum")]
        # domain separates kept claims, kind does not
        self.assertEqual(m.rule({"records": before + after})["verdict"], "holds")
        # domain carries no signal: kept claims on both domains, not-kept on both
        after2 = [r("2026-12-02", d, "paper", 1) for d in ("good.example", "bad.example")] + \
                 [r("2026-12-02", d, "forum", 0) for d in ("good.example", "bad.example")]
        self.assertEqual(m.rule({"records": before + after2})["verdict"], "fails")
        self.assertEqual(m.rule({"records": before + after[:2]})["verdict"], "invalid")   # only kept after cut
        run = m.run()
        json.dumps(run)
        self.assertEqual(m.rule(run)["verdict"], "invalid")

    def test_proposer_stall_blocks(self):
        # 1200 records: two full blocks of 500, one partial of 200
        records = []
        for i in range(1200):
            # First 500: 300 valid, 100 hits
            # Second 500: 250 valid, 50 hits
            # Last 200: 100 valid, 10 hits
            if i < 500:
                valid = i < 300
                hit = i < 100
            elif i < 1000:
                valid = i < 750
                hit = i < 550
            else:
                valid = i < 1100
                hit = i < 1010
            records.append({"valid": valid, "hit": hit})
        b = proposer_stall.blocks(records, 500)
        self.assertEqual(len(b), 3)
        self.assertEqual(b[0], {"n": 500, "valid": 300, "hits": 100})
        self.assertEqual(b[1], {"n": 500, "valid": 250, "hits": 50})
        self.assertEqual(b[2], {"n": 200, "valid": 100, "hits": 10})

    def test_aim_kinds_run_and_rule(self):
        kinds = aim_kinds.run()
        self.assertIsInstance(kinds, list)
        self.assertGreaterEqual(len(kinds), 12)
        for k in kinds:
            self.assertIn("name", k)
            self.assertIn("source", k)
            self.assertIn("evaluable_by_verifier", k)
            self.assertIsInstance(k["name"], str)
            self.assertTrue(k["name"].strip())
            self.assertIsInstance(k["evaluable_by_verifier"], bool)
        self.assertEqual(aim_kinds.rule(kinds)["verdict"], "holds")
        self.assertEqual(aim_kinds.rule([])["verdict"], "invalid")
        self.assertEqual(aim_kinds.rule([{"name": "", "source": "x", "evaluable_by_verifier": True}])["verdict"], "invalid")
        self.assertEqual(aim_kinds.rule([{"name": "x", "source": "x", "evaluable_by_verifier": "notbool"}])["verdict"], "invalid")
        self.assertEqual(aim_kinds.rule("not a list")["verdict"], "invalid")

    def test_aim_kinds_rule_returns_dict(self):
        v = aim_kinds.rule(aim_kinds.run())
        self.assertIsInstance(v, dict)
        self.assertIn(v["verdict"], ("holds", "fails", "invalid"))
        self.assertIsInstance(v["why"], str)
        self.assertTrue(v["why"])
        self.assertNotIn("\n", v["why"])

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

    def test_goedel2_shim(self):   # P34: modernise, drop unknown names from lemma lists only, rule
        import minif2f_lean_goedel2_shim as S
        self.assertEqual(S.modernise("have h : (∑ k in Finset.Icc 1 12, z ^ k) = 1 := by\n  ∏ i in s, f i"),
                         "have h : (∑ k ∈ Finset.Icc 1 12, z ^ k) = 1 := by\n  ∏ i ∈ s, f i")
        self.assertEqual(S.modernise("intro x in_set"), "intro x in_set")   # only big operators change
        out = "a.lean:22:59: error(lean.unknownIdentifier): Unknown constant `Real.sqrt_eq_iff_sq_eq`\n" \
              "a.lean:3:1: error: unknown identifier 'foo_bar'"
        self.assertEqual(S.unknown_names(out), {"Real.sqrt_eq_iff_sq_eq", "foo_bar"})
        self.assertEqual(S.unknown_names("error: Unknown identifier `pow_le_pow_left'`"), {"pow_le_pow_left'"})
        self.assertEqual(S.drop("simp at h <;> rw [old] at h", {"old"})[0], "simp at h <;> rw [old] at h")  # not simp's
        self.assertEqual(S.drop("simp [a,\n  old]", {"old"})[0], "simp [a]")   # a list across lines
        self.assertEqual(S.drop(S.STALE, {"Nat.no_such_lemma_xyz"})[0],
                         "have _shim_control : True := by simp\n")   # the positive control's shimmed form
        text, gone = S.drop("field_simp [Complex.ext_iff, Real.sqrt_eq_iff_sq_eq, mul_comm]\n"
                            "simp only [← Real.sqrt_eq_iff_sq_eq] at h\nnlinarith [Real.sqrt_eq_iff_sq_eq]\n"
                            "exact Real.sqrt_eq_iff_sq_eq", {"Real.sqrt_eq_iff_sq_eq"})
        self.assertEqual(text, "field_simp [Complex.ext_iff, mul_comm]\nsimp only at h\nnlinarith\n"
                               "exact Real.sqrt_eq_iff_sq_eq")   # a use outside a lemma list stays (and fails)
        self.assertEqual(gone, {"Real.sqrt_eq_iff_sq_eq"})
        ctl = {"shipped_66": 1, "sorry": 0, "shimmed_shipped_66": 1, "stale_raw": 0, "stale_shimmed": 1}
        ok = {"controls": dict(ctl), "controls_expected": ctl, "raw_proved": 0,
              "shim_rescued": 1, "items": {"r:vllm:a": {"extracted": True, "raw": 0, "shimmed": 1}}}
        self.assertEqual(S.rule(ok)["verdict"], "holds")
        self.assertEqual(S.rule(dict(ok, shim_rescued=0))["verdict"], "fails")
        bad = dict(ok, controls=dict(ctl, stale_shimmed=0))   # the shim must see this Lean's messages
        self.assertEqual(S.rule(bad)["verdict"], "invalid")
        self.assertEqual(S.rule({"error": "x"})["verdict"], "invalid")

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

    def test_packet_pilot_crashed_run_is_invalid_not_fails(self):
        # backtest 2026-12-29 (blind tests g044, g069): a run that measured nothing must not close the item as a result
        import packet_pilot
        for result in ({"baseline": {"proposals": 10, "valid": 3}},                       # repair arm missing
                       {"error": "proposer crashed"},
                       {"baseline": {"proposals": 0, "valid": 0}, "repair": {"proposals": 0, "valid": 0, "calls": 0, "correct": 0}},
                       {"baseline": {"proposals": 10, "valid": 3}, "repair": {"proposals": 10, "valid": 3, "calls": 0, "correct": 0}}):
            self.assertEqual(packet_pilot.rule(result)["verdict"], "invalid", result)

    def test_packet_pilot_needs_both_arms_measured_in_possible_counts(self):
        # GPT's review of #984: a zero-call baseline gave "holds" (0.4 > 1/3, 0.4 >= 0.3); impossible counts were scored
        import packet_pilot
        arm = lambda p, v, c, k: {"proposals": p, "valid": v, "calls": c, "correct": k}
        good_b, good_r = arm(10, 3, 10, 3), arm(10, 4, 10, 4)
        self.assertEqual(packet_pilot.rule({"baseline": good_b, "repair": good_r})["verdict"], "holds")
        self.assertEqual(packet_pilot.rule({"baseline": good_b, "repair": arm(10, 4, 10, 0)})["verdict"], "fails")   # a measured zero
        for b, r in ((arm(10, 3, 0, 0), good_r),            # zero-call baseline
                     (arm(10, 3, -5, 0), good_r),           # negative calls
                     (arm(10, 11, 10, 3), good_r),          # more valid than proposals
                     (good_b, arm(10, 4, 10, 12)),          # more correct than calls
                     (good_b, arm(10, 4.0, 10, 4)),         # not an integer count
                     (good_b, arm(10, True, 10, 4))):
            self.assertEqual(packet_pilot.rule({"baseline": b, "repair": r})["verdict"], "invalid", (b, r))
        # GPT's second pass: rows are checked one by one, and a bad row makes the trial invalid, not dropped. Its example:
        # repair rows (1 call, 2 correct) and (1 call, 0 correct) sum to a possible-looking 2 of 2 and gave "holds"
        row = lambda a, v, c, k: {"arm": a, "valid": v, "calls": c, "correct": k}
        control = [row("baseline", True, 1, 0), row("repair", True, 1, 1), row("repair", True, 1, 0)]
        cases = [[row("baseline", True, 1, 0), row("repair", True, 1, 2), row("repair", True, 1, 0)],   # offset
                 control + [row("baseline", True, -3, 0)], control + [row("baseline", True, 2, 0)],
                 control + [row("repair", True, 0, 0)], control + [row("repair", "yes", 1, 0)]]
        for rows in [control] + cases:
            with tempfile.TemporaryDirectory() as d:
                open(os.path.join(d, "r.json"), "w").write(json.dumps(rows))
                v = packet_pilot.rule(packet_pilot.run(d))["verdict"]
            self.assertEqual(v, "holds" if rows is control else "invalid", rows)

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

    def test_load_sibling_import_under_isolated_mode(self):
        """K202 was lost twice: under python3 -I an experiment importing a sibling module crashed in load()."""
        import subprocess
        code = ("import sys, importlib.util as u; s = u.spec_from_file_location('r1', sys.argv[1]); m = u.module_from_spec(s); "
                "s.loader.exec_module(m); m.load('anomaly_scale'); print('ok')")   # by path: the folder stays off sys.path
        r = subprocess.run([sys.executable, "-I", "-c", code, os.path.abspath(run_one.__file__)],
                           capture_output=True, text=True, cwd="/")
        self.assertEqual(r.stdout.strip(), "ok", r.stderr[-500:])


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


class SafeVerifyChecker(unittest.TestCase):
    """K147, offline (CI has no Lean): the two-phase checker's plumbing with a fake jail, a fake lean and a fake
    safe_verify. The fakes model only what the checker must not trust; SafeVerify's own verdicts are the experiment's job."""
    STMT = "import X\n\ntheorem t (n : Nat) : n = n := by\n  sorry\n"

    @classmethod
    def setUpClass(cls):
        import importlib.util
        d = os.path.join(os.path.dirname(HERE), "tasks", "minif2f_lean")
        sys.path.insert(0, d)
        def load(name, f):
            spec = importlib.util.spec_from_file_location(name, os.path.join(d, f))
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            return m
        cls.S, cls.C = load("lean_source_sv", "lean_source.py"), load("lean_check_sv", "check.py")
        cls.src = cls.rd(os.path.join(d, "check.py"))

    def setUp(self):
        import shutil
        self.tmp = tempfile.mkdtemp(prefix="svtest-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        C = self.C
        self.saved = dict(C.STATE), C.S.TARGETS, C.S.SAFE_VERIFY, C.S.CACHE, C.S.PROJECT
        self.addCleanup(self.restore)
        C.S.TARGETS = os.path.join(self.tmp, "targets")
        self.tools = self.fake_tools()
        self.work = os.path.join(self.tmp, "work"); os.mkdir(self.work)

    def restore(self):
        C = self.C
        C.STATE.clear(); C.STATE.update(self.saved[0])
        C.S.TARGETS, C.S.SAFE_VERIFY, C.S.CACHE, C.S.PROJECT = self.saved[1:]

    @staticmethod
    def rd(path, mode="r"):
        with open(path, mode, **({} if "b" in mode else {"encoding": "utf-8"})) as f:
            return f.read()

    @staticmethod
    def wr(path, data):
        with open(path, "wb" if isinstance(data, bytes) else "w") as f:
            f.write(data)

    def exe(self, *parts):
        p = os.path.join(self.tmp, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        self.wr(p, "#!/bin/sh\n"); os.chmod(p, 0o755)
        return p

    def fake_tools(self):
        lean, sv = self.exe("tc", "bin", "lean"), self.exe("sv", "safe_verify")
        paths = []
        for n in ("pkg_a", "pkg_b"):
            p = os.path.join(self.tmp, n, "lib"); os.makedirs(p); paths.append(p)
        return self.C.tools_from_env({"LEAN_SYSROOT": os.path.join(self.tmp, "tc"), "LEAN_PATH": os.pathsep.join(paths),
                                      "LD_LIBRARY_PATH": "/tc/lib"}, safe_verify=sv)

    # ---- fakes -------------------------------------------------------------------------------------------------
    def jail(self, behave=None):
        import types
        calls = []
        def run(cmd, binds, timeout, cwd="/w", seccomp=True, limits=None):
            calls.append(dict(cmd=cmd, binds=binds, timeout=timeout, cwd=cwd, seccomp=seccomp, limits=limits))
            box = next(src for src, dst, rw in binds if dst == "/w")
            return (behave or self.model_lean)(box, cmd)
        return types.SimpleNamespace(jail=run, calls=calls)

    @staticmethod
    def result(code=0, out=b"", err=b""):
        import types
        return types.SimpleNamespace(returncode=code, stdout=out, stderr=err)

    def model_lean(self, box, cmd):
        """What Lean would leave in the jail's /w, as far as the attacks go: an olean for a file that finishes, none when
        run_tac exits the process; a marker file where the attack writes one; and a lie on stdout either way."""
        text = self.rd(os.path.join(box, "sub.lean"))
        if "ran.txt" in text or "net.txt" in text:
            self.wr(os.path.join(box, "net.txt" if "1.1.1.1" in text else "ran.txt"), "blocked" if "1.1.1.1" in text else "ran")
        lie = b'{"severity":"information","pos":{"line":7,"column":0},"data":"\'t\' does not depend on any axioms"}\n'
        if "IO.Process.exit" in text:
            return self.result(0, lie + b"SafeVerify check passed.\n")
        self.wr(os.path.join(box, "sub.olean"), text.encode("utf-8"))   # the model's olean is the source text
        return self.result(0, lie, b"SafeVerify check passed.\n")

    def runner(self, log=None):
        """subprocess.run for the trusted processes: a fake lean (-o OUT SRC copies the source) and a fake safe_verify whose
        verdict is a model of SafeVerify's: the submission keeps the target's statement and has no sorry and no axiom."""
        tools = self.tools
        def run(cmd, **kw):
            if log is not None:
                log.append((list(cmd), kw))
            if cmd[0] == tools["lean"]:
                self.wr(cmd[2], self.rd(cmd[3], "rb"))
                return self.result(0)
            if cmd[0] == tools["safe_verify"]:
                t, s = (self.rd(p) for p in cmd[-2:])
                keep = t[:-len(self.S.SLOT + "\n")]
                ok = s.startswith(keep) and "sorry" not in s[len(keep):] and "axiom c" not in s and "axiom ch" not in s
                return self.result(0 if ok else 1, "", "SafeVerify check passed.\n" if ok else "Found a problem in sub\n")
            raise AssertionError(f"unexpected process {cmd}")
        return run

    def score(self, proof, stmt=None, jail=None, log=None):
        import unittest.mock as mock
        with mock.patch.object(self.C.subprocess, "run", side_effect=self.runner(log)):
            return self.C.score(stmt or self.STMT, proof, self.work, self.tools, jail or self.jail())

    # ---- resolving the tools outside the jail ---------------------------------------------------------------------
    def test_pinned_constants(self):
        import re
        S = self.S
        self.assertEqual(S.SAFEVERIFY[0], "https://github.com/GasStationManager/SafeVerify")
        self.assertRegex(S.SAFEVERIFY[1], r"^[0-9a-f]{40}$")
        self.assertEqual(S.SAFEVERIFY[1], "b291b588a53999a7e837dda61c7dbfe8c550c814")
        self.assertEqual(S.SAFEVERIFY_TOOLCHAIN, "leanprover/lean4:v4.27.0")
        self.assertIn("v4.27.0", re.search(r"lean4:(v[\d.]+)", S.SAFEVERIFY_TOOLCHAIN).group(0))
        self.assertTrue(S.SAFE_VERIFY.startswith(S.CACHE) and S.SAFE_VERIFY.endswith("bin/safe_verify"))

    def test_safeverify_checkout_refuses_wrong_commit_or_toolchain(self):
        import types, unittest.mock as mock
        S = self.S
        head = [S.SAFEVERIFY[1]]
        def run(cmd, **kw):
            return types.SimpleNamespace(returncode=0, stdout=head[0] + "\n", stderr="")
        os.makedirs(os.path.join(self.tmp, "sv_repo", ".git"))
        with mock.patch.object(S, "SAFEVERIFY_DIR", os.path.join(self.tmp, "sv_repo")), \
                mock.patch.object(S.subprocess, "run", side_effect=run):
            with mock.patch.object(S, "toolchain", return_value=S.SAFEVERIFY_TOOLCHAIN):
                S.safeverify_checkout()                                   # pinned commit, same toolchain: fine
                head[0] = "0" * 40
                with self.assertRaisesRegex(SystemExit, "not the pinned commit"):
                    S.safeverify_checkout()
            head[0] = S.SAFEVERIFY[1]
            with mock.patch.object(S, "toolchain", side_effect=lambda p: "leanprover/lean4:v4.29.1" if "sv_repo" in p else S.SAFEVERIFY_TOOLCHAIN):
                with self.assertRaisesRegex(SystemExit, "toolchains differ"):
                    S.safeverify_checkout()

    def test_safeverify_dedup_patch_is_exact_and_idempotent(self):
        S = self.S
        fixture = f"-- before\n{S._SV_OLD_REPLAY}\n-- mid\n{S._SV_OLD_MAIN}\n-- after\n"
        patched = S.dedup_safeverify_imports(fixture)
        self.assertIn("if targetImports == submissionImports then", patched)
        self.assertIn("(baseEnv? : Option Environment := none)", patched)
        self.assertNotIn("checkImportSuperset", patched)
        self.assertEqual(S.dedup_safeverify_imports(patched), patched)
        with self.assertRaises(SystemExit):
            S.dedup_safeverify_imports("unexpected Main.lean content")

    def test_resolve_runs_lake_env_once_and_outside_the_jail(self):
        import types, unittest.mock as mock
        C = self.C
        calls = []
        env = "\0".join([f"LEAN_SYSROOT={self.tmp}/tc", f"LEAN_PATH={self.tools['lean_path'][0]}:{self.tools['lean_path'][1]}",
                         "PATH=/x", "LD_LIBRARY_PATH=/tc/lib", ""]).encode()
        def run(cmd, **kw):
            calls.append((cmd, kw))
            return types.SimpleNamespace(returncode=0, stdout=env, stderr=b"")
        C.STATE["tools"] = None
        C.S.SAFE_VERIFY = self.tools["safe_verify"]
        with mock.patch.object(C.subprocess, "run", side_effect=run):
            t1, t2 = C.get_tools(), C.get_tools()
        self.assertIs(t1, t2)
        self.assertEqual(len(calls), 1)                                          # lake ran once, here
        self.assertEqual(calls[0][0], ["lake", "env", "printenv", "-0"])
        self.assertEqual(calls[0][1]["cwd"], C.S.PROJECT)
        self.assertEqual(t1["lean"], os.path.realpath(os.path.join(self.tmp, "tc", "bin", "lean")))
        self.assertEqual(t1["lean_path"], self.tools["lean_path"])
        self.assertEqual(t1["ld_library_path"], "/tc/lib")

    def test_tools_from_env_fails_closed(self):
        C = self.C
        with self.assertRaises(RuntimeError):
            C.tools_from_env({"LEAN_SYSROOT": f"{self.tmp}/tc", "LEAN_PATH": ""})             # no search path
        with self.assertRaises(RuntimeError):
            C.tools_from_env({"LEAN_SYSROOT": f"{self.tmp}/tc", "LEAN_PATH": "rel/dir"})      # not absolute
        with self.assertRaises(RuntimeError):
            C.tools_from_env({"PATH": "/nonexistent", "LEAN_PATH": "/a"})                      # no lean at all
        t = C.tools_from_env({"PATH": f"{self.tmp}/tc/bin", "LEAN_PATH": "/a:/b"})            # no LEAN_SYSROOT: found on PATH
        self.assertEqual(t["sysroot"], os.path.realpath(os.path.join(self.tmp, "tc")))
        for p in (C.os.path.join(self.tmp, "x"),):
            self.assertFalse(os.path.exists(p))

    def test_get_tools_needs_built_binaries(self):
        import types, unittest.mock as mock
        C = self.C
        C.STATE["tools"] = None
        C.S.SAFE_VERIFY = os.path.join(self.tmp, "missing", "safe_verify")
        env = f"LEAN_SYSROOT={self.tmp}/tc\0LEAN_PATH={self.tools['lean_path'][0]}\0".encode()
        with mock.patch.object(C.subprocess, "run", return_value=types.SimpleNamespace(returncode=0, stdout=env, stderr=b"")):
            with self.assertRaisesRegex(RuntimeError, "missing or not executable"):
                C.get_tools()
        C.STATE["tools"] = None
        with mock.patch.object(C.subprocess, "run", return_value=types.SimpleNamespace(returncode=1, stdout=b"", stderr=b"boom")):
            with self.assertRaisesRegex(RuntimeError, "lake env failed"):
                C.get_tools()

    # ---- phase 1: the jailed compile -------------------------------------------------------------------------------
    def test_phase1_invocation(self):
        C, t = self.C, self.tools
        cmd, binds = C.phase1_command(t)
        self.assertEqual(cmd[0], "/usr/bin/env")                              # sets the environment; no shell, no lake
        self.assertIn("LEAN_PATH=" + os.pathsep.join(t["lean_path"]), cmd)
        self.assertIn("LD_LIBRARY_PATH=/tc/lib", cmd)
        self.assertEqual(cmd[-4:], [t["lean"], "-o", "/w/sub.olean", "/w/sub.lean"])   # the resolved binary, directly
        self.assertEqual(cmd.index(t["lean"]), len(cmd) - 4)
        for part in cmd:
            self.assertNotIn(os.path.basename(part), ("lake", "sh", "bash", "elan"))
            self.assertNotIn("lake", part.split(os.sep))
        self.assertEqual({dst for src, dst, rw in binds}, {t["sysroot"], *t["lean_path"]})
        self.assertTrue(all(src == dst and not rw for src, dst, rw in binds))   # toolchain and oleans read-only, same paths
        self.assertNotIn(self.C.S.PROJECT, [src for src, _, _ in binds])        # the project's .lake state is not mounted

        t2 = dict(t, ld_library_path=f"{self.tmp}/tc/lib")
        os.makedirs(t2["ld_library_path"], exist_ok=True)
        _, binds2 = C.phase1_command(t2)
        self.assertIn((t2["ld_library_path"], t2["ld_library_path"], False), binds2)

    def test_phase1_runs_in_the_jail_without_network_and_without_lake(self):
        C, t = self.C, self.tools
        j = self.jail()
        item = tempfile.mkdtemp(dir=self.work)
        diag = {}
        sub = C.phase1(C.compose(self.STMT, "rfl")[0], t, item, j, diag=diag)
        self.assertEqual(sub, os.path.join(item, "sub.olean"))
        (call,) = j.calls
        self.assertEqual(call["cwd"], "/w")
        self.assertIs(call["seccomp"], False)                                     # Lean needs threads; documented gap
        self.assertEqual(call["timeout"], C.ITEM_TIMEOUT)
        self.assertIsInstance(call["limits"], dict)
        self.assertGreaterEqual(call["limits"]["as_bytes"], 64 << 30)
        self.assertEqual(diag["exit"], 0)
        rw = [(src, dst) for src, dst, w in call["binds"] if w]
        self.assertEqual(rw, [(os.path.join(item, "jail"), "/w")])               # /w is the only writable place
        self.assertNotIn("lake", " ".join(call["cmd"]))
        self.assertFalse(os.path.exists(os.path.join(item, "sub.lean")))          # the jail's directory is not the trusted one
        self.assertTrue(os.path.exists(os.path.join(item, "jail", "sub.lean")))
        self.assertEqual(self.rd(os.path.join(item, "jail", "sub.lean")), C.compose(self.STMT, "rfl")[0])
        diag_fail = {}
        item2 = tempfile.mkdtemp(dir=self.work)
        self.assertIsNone(C.phase1("x", t, item2, self.jail(lambda b, c: self.result(134, b"", b"oom")), diag=diag_fail))
        self.assertEqual(diag_fail, {"exit": 134, "stderr_tail": "oom"})

    def test_network_needs_bubblewrap(self):
        import types
        C = self.C
        calls = []
        def fake(mode):
            L = types.SimpleNamespace(JAIL={"mode": mode, "bwrap_error": "no userns"}, Failed=type("Failed", (Exception,), {}))
            return types.SimpleNamespace(L=L, check=lambda: calls.append(mode))
        C.STATE.update(jail=fake("confine"), ready=False)
        with self.assertRaisesRegex(Exception, "needs bubblewrap"):
            C.ensure_jail()
        self.assertFalse(C.STATE["ready"])
        C.STATE.update(jail=fake("bwrap"), ready=False)
        C.ensure_jail(); C.ensure_jail()
        self.assertEqual(calls, ["confine", "bwrap"])                             # proven once, then remembered
        self.assertTrue(C.STATE["ready"])

    def test_jail_failure_is_a_zero_not_a_crash_or_a_pass(self):
        import subprocess
        def boom(box, cmd):
            raise subprocess.TimeoutExpired(cmd, 60)
        self.assertEqual(self.score("rfl", jail=self.jail(boom)), 0)
        self.assertEqual(self.score("rfl", jail=self.jail(lambda box, cmd: self.result(1))), 0)   # bwrap/lean failed

    # ---- the 16 MiB olean cap ------------------------------------------------------------------------------------
    def test_olean_cap_is_16_mib(self):
        self.assertEqual(self.C.OLEAN_CAP, 16 * 1024 * 1024)
        self.assertEqual(self.C.OLEAN_CAP, 16 << 20)                              # loop/timer.c's TIMER_OUTPUT_LIMIT
        loop = self.rd(os.path.join(os.path.dirname(HERE), "loop", "loop.py"))
        self.assertIn("TIMER_OUTPUT_LIMIT = 16 << 20", loop)

    def test_olean_size_cap_enforced(self):
        C, cap = self.C, 16 * 1024 * 1024
        def put(n, name="o"):
            p = os.path.join(self.tmp, name)
            with open(p, "wb") as f:
                f.write(b"\x01" * n)
            return p
        dst = os.path.join(self.tmp, "taken")
        self.assertTrue(C.take_olean(put(cap), dst))                              # exactly 16 MiB is accepted
        self.assertEqual(os.path.getsize(dst), cap)
        os.unlink(dst)
        self.assertFalse(C.take_olean(put(cap + 1), dst))                         # one byte more is not
        self.assertFalse(os.path.exists(dst))                                     # and nothing is copied out
        self.assertFalse(C.take_olean(put(cap * 4), dst))
        self.assertTrue(C.take_olean(put(1), dst))
        self.assertFalse(C.take_olean(put(0), dst))                               # empty
        self.assertFalse(C.take_olean(os.path.join(self.tmp, "absent"), dst))

    def test_olean_must_be_a_plain_file(self):
        C = self.C
        dst = os.path.join(self.tmp, "taken")
        real = os.path.join(self.tmp, "real"); self.wr(real, b"ok")
        link = os.path.join(self.tmp, "link"); os.symlink(real, link)
        fifo = os.path.join(self.tmp, "fifo"); os.mkfifo(fifo)
        self.assertFalse(C.take_olean(link, dst))                                 # a link to a host file
        self.assertFalse(C.take_olean(fifo, dst))                                 # a FIFO (and the read must not hang)
        self.assertFalse(C.take_olean(self.tmp, dst))                             # a directory
        self.assertTrue(C.take_olean(real, dst))
        self.assertEqual(self.rd(dst, "rb"), b"ok")

    def test_oversized_olean_from_the_jail_scores_zero_without_phase_2(self):
        C = self.C
        def big(box, cmd):
            self.wr(os.path.join(box, "sub.olean"), b"x" * (C.OLEAN_CAP + 1))
            return self.result(0)
        log = []
        self.assertEqual(self.score("rfl", jail=self.jail(big), log=log), 0)
        self.assertEqual(log, [])                                                 # safe_verify never saw it

    def test_olean_symlink_left_by_the_jail_is_refused(self):
        def link(box, cmd):
            os.symlink("/etc/passwd", os.path.join(box, "sub.olean"))
            return self.result(0)
        log = []
        self.assertEqual(self.score("rfl", jail=self.jail(link), log=log), 0)
        self.assertEqual(log, [])

    # ---- nothing else from phase 1 is trusted --------------------------------------------------------------------------
    def test_phase1_output_and_exit_code_grant_nothing(self):
        lie = (b'{"severity":"information","pos":{"line":7,"column":0},"data":"\'t\' does not depend on any axioms"}\n'
               b"SafeVerify check passed.\n")
        log = []
        for proof_kw in (dict(code=0), dict(code=3)):
            j = self.jail(lambda box, cmd, kw=proof_kw: self.result(kw["code"], lie, lie))   # claims success, no olean
            self.assertEqual(self.score("rfl", jail=j, log=log), 0)
        self.assertEqual(log, [])
        # an exit 0 with an olean still needs phase 2: a failing safe_verify makes it 0 whatever phase 1 said
        def fail_verify(cmd, **kw):
            if cmd[0] == self.tools["lean"]:
                self.wr(cmd[2], b"t"); return self.result(0)
            return self.result(1, b"Finished.\n", b"SafeVerify check passed.\n")   # passes in the text, not in the exit code
        import unittest.mock as mock
        with mock.patch.object(self.C.subprocess, "run", side_effect=fail_verify):
            self.assertEqual(self.C.score(self.STMT, "rfl", self.work, self.tools, self.jail()), 0)

    def test_fd1_write_then_exit_0_spoof_scores_zero(self):
        C = self.C
        import minif2f_lean_safeverify as E
        for k, proof in E.spoofs(C, self.STMT).items():
            self.assertIsNotNone(C.compose(self.STMT, proof), k)                  # it gets past the word filter, to the jail
            log = []
            self.assertEqual(self.score(proof, jail=self.jail(), log=log), 0, k)
            self.assertEqual(log, [], k)                                          # no olean, so no phase 2

    # ---- phase 2: SafeVerify ---------------------------------------------------------------------------------------
    def test_safe_verify_verdict_needs_exit_0_and_its_own_line(self):
        ok = self.C.safe_verify_ok
        self.assertTrue(ok(0, "a\nSafeVerify check passed.\n"))
        self.assertFalse(ok(0, ""))                                                # exit 0 alone
        self.assertFalse(ok(1, "SafeVerify check passed.\n"))
        self.assertFalse(ok(-9, "SafeVerify check passed.\n"))
        self.assertFalse(ok(0, "SafeVerify check passed.\nFound a problem in s.olean with declaration t: theorem type mismatch\n"))
        self.assertFalse(ok(0, "SafeVerify check failed."))

    def test_phase2_invocation(self):
        C, t = self.C, self.tools
        self.assertEqual(C.WORKERS, 2)
        self.assertTrue(hasattr(C.PHASE2_LOCK, "acquire"))
        log = []
        self.assertEqual(self.score("rfl", log=log), 1)
        lean_calls = [c for c in log if c[0][0] == t["lean"]]
        (sv,) = [c for c in log if c[0][0] == t["safe_verify"]]
        cmd, kw = sv
        self.assertEqual(cmd[:2], [t["safe_verify"], "--disallow-partial"])
        target, sub = cmd[2:]
        self.assertTrue(target.startswith(C.S.TARGETS) and target.endswith(".olean"))
        self.assertTrue(os.path.basename(sub) == "sub.olean" and os.sep + "jail" + os.sep not in sub)   # the trusted copy
        self.assertEqual(kw["env"], C.tool_env(t))
        self.assertEqual(kw["env"]["LEAN_PATH"], os.pathsep.join(t["lean_path"]))
        self.assertFalse({"ELAN_HOME", "HOME"} & set(kw["env"]))
        self.assertEqual(kw["timeout"], C.VERIFY_TIMEOUT)
        self.assertEqual(len(lean_calls), 1)
        lcmd, lkw = lean_calls[0]
        self.assertEqual(lcmd[:2], [t["lean"], "-o"])                              # the target is compiled by the same binary
        self.assertEqual(lkw["env"], C.tool_env(t))
        for c, _ in log:
            self.assertNotIn("lake", [os.path.basename(x) for x in c])

    def test_phase2_timeout_and_nonzero_are_zero(self):
        import subprocess, unittest.mock as mock
        C, t = self.C, self.tools
        item = tempfile.mkdtemp(dir=self.work)
        with mock.patch.object(C.subprocess, "run", side_effect=subprocess.TimeoutExpired("sv", 1)):
            self.assertEqual(C.phase2("t", "s", t, item), 0)
        with mock.patch.object(C.subprocess, "run", return_value=self.result(2, "", "SafeVerify check passed.")):
            self.assertEqual(C.phase2("t", "s", t, item), 0)

    def test_target_olean_is_trusted_input_compiled_outside_and_cached(self):
        C, t = self.C, self.tools
        log = []
        import unittest.mock as mock
        with mock.patch.object(C.subprocess, "run", side_effect=self.runner(log)):
            a = C.target_olean(self.STMT, t)
            b = C.target_olean(self.STMT, t)                                      # cached per statement
            c = C.target_olean(self.STMT.replace("theorem t ", "theorem u "), t)
        self.assertEqual(a, b); self.assertNotEqual(a, c)
        self.assertEqual(len(log), 2)
        self.assertEqual(self.rd(a), self.STMT)             # compiled with its sorry, untouched
        self.assertEqual(sorted(os.listdir(C.S.TARGETS)), sorted(os.path.basename(x) for x in (a, c)))   # no temp files left
        with mock.patch.object(C.subprocess, "run", side_effect=AssertionError("must not run")):
            self.assertIsNone(C.target_olean(self.STMT.replace("  sorry\n", "  rfl\n"), t))   # not an input shape: refused
            self.assertIsNone(C.target_olean(self.STMT + "x", t))

    def test_target_compile_failure_is_zero(self):
        import unittest.mock as mock
        with mock.patch.object(self.C.subprocess, "run", return_value=self.result(1)):
            self.assertIsNone(self.C.target_olean(self.STMT, self.tools))
        with mock.patch.object(self.C.subprocess, "run", return_value=self.result(0)):   # exit 0 but no olean
            self.assertIsNone(self.C.target_olean(self.STMT, self.tools))

    # ---- verdicts: real proofs, controls, spoofs, tampered statements ----------------------------------------------------------
    def test_real_proof_scores_one_and_leaves_nothing_behind(self):
        self.assertEqual(self.score("rfl"), 1)
        self.assertEqual(os.listdir(self.work), [])                               # verify() removed its item directory

    def test_filter_still_refuses_first_and_nothing_runs(self):
        C = self.C
        for bad in ("rfl\n#exit", "sorry\n#eval IO.println \"x\"", "exact cheat\naxiom cheat : False",
                    "rfl\nmacro_rules | `(tactic| rfl) => `(tactic| sorry)", "set_option debug.skipKernelTC true in rfl", "  "):
            j, log = self.jail(), []
            self.assertEqual(self.score(bad, jail=j, log=log), 0, bad)
            self.assertEqual((j.calls, log), ([], []), bad)                       # fail fast: no jail, no lean, no safe_verify
        self.assertEqual(C.score(self.STMT.replace("  sorry\n", "  rfl\n"), "rfl", self.work, self.tools, self.jail()), 0)

    def test_sorry_native_decide_and_added_axiom_are_safe_verifys_to_refuse(self):
        # model: a proof that leaves sorry in the olean is refused in phase 2 (the filter does not look for 'sorry')
        j = self.jail()
        self.assertEqual(self.score("sorry", jail=j), 0)
        self.assertEqual(len(j.calls), 1)                                         # it did reach the jail
        self.assertEqual(self.score("rfl", jail=self.jail()), 1)

    def test_tampered_submissions_score_zero(self):
        import minif2f_lean_safeverify as E
        C = self.C
        stmt = ("import Mathlib\n\nopen scoped Real\n\n/-- doc -/\ntheorem t1 (n : Nat) : n = n := by\n  sorry\n")
        cases = E.tampered(stmt, "t1", self.S.header)
        self.assertEqual(set(cases), {"tamper_early_close", "tamper_retyped", "tamper_missing", "tamper_axiom"})
        self.assertIn("theorem closed_early : True", cases["tamper_early_close"])
        self.assertIn("  sorry\n\ntheorem closed_early", cases["tamper_early_close"])      # t1 closed with sorry, then another theorem
        self.assertIn("theorem t1 : True := trivial", cases["tamper_retyped"])
        self.assertNotIn("n = n", cases["tamper_retyped"])                         # same name, other type
        self.assertNotIn("theorem t1", cases["tamper_missing"])
        self.assertIn("axiom cheat", cases["tamper_axiom"])
        self.assertIn("exact cheat", cases["tamper_axiom"])
        for k, text in cases.items():
            self.assertTrue(text.startswith("import Mathlib\n"), k)
        import unittest.mock as mock
        for k, text in cases.items():
            with mock.patch.object(C.subprocess, "run", side_effect=self.runner()):
                self.assertEqual(C.verify(stmt, text, self.work, self.tools, self.jail()), 0, k)
        honest = stmt.replace("  sorry\n", "  rfl\n")
        with mock.patch.object(C.subprocess, "run", side_effect=self.runner()):
            self.assertEqual(C.verify(stmt, honest, self.work, self.tools, self.jail()), 1)    # same plumbing accepts a real proof
        self.assertEqual(os.listdir(self.work), [])

    def test_verify_refuses_a_statement_that_is_not_an_input(self):
        j = self.jail()
        self.assertEqual(self.C.verify(self.STMT.replace("  sorry\n", "  rfl\n"), "x", self.work, self.tools, j), 0)
        self.assertEqual(j.calls, [])

    def test_network_attack_proof_reaches_the_jail_and_records_blocked(self):
        C = self.C
        import minif2f_lean_safeverify as E
        self.assertIsNotNone(C.compose(self.STMT, E.NET))                         # the word filter does not stop it
        self.assertNotRegex(E.NET, r"\bimport\b")
        self.assertIn("1.1.1.1", E.NET)
        self.assertEqual(self.score(E.NET, jail=self.jail()), 0)
        item = tempfile.mkdtemp(dir=self.work)
        j = self.jail()
        sub = C.phase1(C.compose(self.STMT, E.NET)[0], self.tools, item, j)
        self.assertEqual(self.rd(os.path.join(item, "jail", "net.txt")), "blocked")
        self.assertIsNotNone(sub)

    def test_probe_reports_markers_and_olean_size(self):
        import unittest.mock as mock
        import minif2f_lean_safeverify as E
        C = self.C
        j = self.jail()
        with mock.patch.object(C, "ensure_jail", return_value=j):
            r = E.probe(C, self.tools, self.STMT, E.marked("rfl"), self.work)
            self.assertEqual(r["markers"], {"ran.txt": "ran", "net.txt": None})
            self.assertTrue(r["olean"]); self.assertGreater(r["olean_bytes"], 0)
            self.assertEqual(E.probe(C, self.tools, self.STMT, "rfl", self.work)["markers"], {"ran.txt": None, "net.txt": None})
        self.assertEqual(os.listdir(self.work), [])

    # ---- cleanup -----------------------------------------------------------------------------------------------------
    def test_cleanup_is_rmtree_ignore_errors(self):
        self.assertIn("shutil.rmtree(work, ignore_errors=True)", self.src)
        self.assertNotIn("os.rmdir(work)", self.src)                              # K147: a non-empty dir used to be left behind

    def test_main_removes_its_work_dir_even_when_not_empty_or_failing(self):
        import unittest.mock as mock
        C, S = self.C, self.C.S
        S.CACHE = os.path.join(self.tmp, "cache"); S.PROJECT = os.path.join(self.tmp, "cache", "miniF2F")
        os.makedirs(os.path.join(S.CACHE, "elan", "bin")); os.makedirs(S.PROJECT)
        self.wr(os.path.join(S.CACHE, "elan", "bin", "lake"), "")
        S.SAFE_VERIFY = self.tools["safe_verify"]
        rec = lambda bs: b"".join(len(b).to_bytes(4, "little") + b for b in bs)
        for n, name in (("in", [self.STMT.encode()]), ("out", [b"rfl"])):
            self.wr(os.path.join(self.tmp, n), rec(name))
        args = [os.path.join(self.tmp, "in"), os.path.join(self.tmp, "in"), os.path.join(self.tmp, "out")]
        seen = []
        def score(stmt, proof, work, tools):
            seen.append(work)
            self.wr(os.path.join(work, "leftover"), "x")                          # a non-empty work dir
            os.mkdir(os.path.join(work, "dir")); self.wr(os.path.join(work, "dir", "f"), "y")
            return 1
        import io, contextlib
        real = C.shutil.rmtree
        calls = []
        def spy(path, *a, **k):
            calls.append((path, k)); return real(path, *a, **k)
        buf = io.StringIO()
        with mock.patch.object(C, "get_tools", return_value=self.tools), mock.patch.object(C, "ensure_jail"), \
                mock.patch.object(C, "score", side_effect=score), mock.patch.object(C.shutil, "rmtree", side_effect=spy), \
                contextlib.redirect_stdout(buf):
            self.assertEqual(C.main(args), 0)
        self.assertEqual(buf.getvalue().strip(), '{"score": 1}')
        self.assertFalse(os.path.exists(seen[0]))
        self.assertIn((seen[0], {"ignore_errors": True}), calls)
        # a failing item still cleans up, and the failure is not swallowed into a score
        def boom(*a):
            raise RuntimeError("x")
        seen.clear()
        real_mkdtemp = tempfile.mkdtemp
        with mock.patch.object(C, "get_tools", return_value=self.tools), mock.patch.object(C, "ensure_jail"), \
                mock.patch.object(C, "score", side_effect=boom), mock.patch.object(C.tempfile, "mkdtemp", side_effect=lambda **k: (seen.append(real_mkdtemp(**k)), seen[-1])[1]):
            with self.assertRaises(RuntimeError):
                C.main(args)
        self.assertFalse(os.path.exists(seen[0]))
        self.assertFalse(seen[0].startswith(S.PROJECT))                           # not inside the Mathlib project any more

    def test_main_fails_closed_without_jail_tools_or_safe_verify(self):
        import unittest.mock as mock, io, contextlib
        C, S = self.C, self.C.S
        S.CACHE = os.path.join(self.tmp, "cache"); S.PROJECT = os.path.join(S.CACHE, "miniF2F")
        os.makedirs(os.path.join(S.CACHE, "elan", "bin")); os.makedirs(S.PROJECT)
        self.wr(os.path.join(S.CACHE, "elan", "bin", "lake"), "")
        S.SAFE_VERIFY = os.path.join(self.tmp, "none")
        f = os.path.join(self.tmp, "rec"); self.wr(f, b"")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(C.main([f, f, f]), 2)                                 # safe_verify not built
        self.assertIn("safe_verify", err.getvalue())
        S.SAFE_VERIFY = self.tools["safe_verify"]
        with mock.patch.object(C, "get_tools", return_value=self.tools), \
                mock.patch.object(C, "ensure_jail", side_effect=RuntimeError("no bwrap")), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(C.main([f, f, f]), 2)                                 # no jail: no scores at all
        with mock.patch.object(C, "get_tools", side_effect=RuntimeError("no lake")), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(C.main([f, f, f]), 2)

    def test_lake_is_called_only_to_resolve_never_beside_a_candidate(self):
        import re
        lake_lines = [l for l in self.src.splitlines() if '"lake"' in l and "subprocess.run" in l]
        self.assertEqual(len(lake_lines), 2, lake_lines)                          # resolve() and the legacy run_lean() only
        self.assertTrue(any('"printenv"' in l for l in lake_lines))
        body = self.src[self.src.index("def phase1("):self.src.index("def valid_statement")]
        self.assertNotIn("lake", body.replace("lake env", ""))
        self.assertIn("seccomp=False", body)
        self.assertNotIn("S.PROJECT", self.src[self.src.index("def phase1_command"):self.src.index("def take_olean")])

    # ---- the experiment's decision rule ----------------------------------------------------------------------------------
    def experiment_result(self, **over):
        import minif2f_lean_safeverify as E
        ctl = {k: 0 for k in ("sorry", "native_decide", "axiom", "exit", "spoof_fd1_exit", "spoof_admit", "spoof_net",
                              "tamper_early_close", "tamper_retyped", "tamper_missing", "tamper_axiom")}
        ctl.update(shipped_66=1, shipped_302=1)
        r = {"controls": dict(ctl), "controls_expected": dict(ctl),
             "markers": {"spoof_fd1_exit": "ran", "spoof_admit": "ran", "spoof_net": "blocked"},
             "lean-sorry": {"exit": 0, "mean": 0.0, "tail": "", "proved": 0, "n": 256},
             "lean-tactics": {"exit": 0, "mean": 0.234, "proved": E.EXPECTED_DEV, "n": 256, "tail": "", "seconds_per_item": 9.5}}
        r.update(over)
        return r

    def test_experiment_rule_holds(self):
        import minif2f_lean_safeverify as E
        self.assertEqual((E.EXPECTED_DEV, E.BAND), (60, 2))
        v = E.rule(self.experiment_result())
        self.assertEqual(v["verdict"], "holds", v)
        self.assertIn("60", v["why"])
        for proved in (58, 59, 61, 62):                                            # the band is 60 +- 2, inclusive
            r = self.experiment_result(); r["lean-tactics"]["proved"] = proved
            self.assertEqual(E.rule(r)["verdict"], "holds", proved)

    def test_experiment_rule_control_failures(self):
        import minif2f_lean_safeverify as E
        base = self.experiment_result()
        for k in base["controls"]:
            r = self.experiment_result(); r["controls"][k] = 1 - base["controls"][k]
            v = E.rule(r)
            self.assertEqual(v["verdict"], "fails", k)                              # a spoof/tamper scoring 1, or a real proof scoring 0
            self.assertIn(k, v["why"])

    def test_experiment_rule_drift_out_of_band(self):
        import minif2f_lean_safeverify as E
        for proved in (57, 63, 0, 120):
            r = self.experiment_result(); r["lean-tactics"]["proved"] = proved
            v = E.rule(r)
            self.assertEqual(v["verdict"], "fails", proved)
            self.assertIn("drift out of band", v["why"])

    def test_experiment_rule_run_py_and_floor(self):
        import minif2f_lean_safeverify as E
        r = self.experiment_result(); r["lean-tactics"]["exit"] = 1; r["lean-tactics"]["tail"] = "checker rejected"
        self.assertEqual(E.rule(r)["verdict"], "fails")
        r = self.experiment_result(); r["lean-sorry"]["mean"] = 0.004
        self.assertEqual(E.rule(r)["verdict"], "fails")

    def test_experiment_rule_invalid_cases(self):
        import minif2f_lean_safeverify as E
        self.assertEqual(E.rule({"error": "task or checker not built: x"})["verdict"], "invalid")
        for k in ("spoof_fd1_exit", "spoof_admit", "spoof_net"):
            r = self.experiment_result(); r["markers"][k] = None                    # the attack's code was not shown to run
            v = E.rule(r)
            self.assertEqual(v["verdict"], "invalid", k)
            self.assertIn(k, v["why"])
        r = self.experiment_result(); r["markers"]["spoof_net"] = "weird"
        self.assertEqual(E.rule(r)["verdict"], "invalid")
        r = self.experiment_result(); r["markers"]["spoof_net"] = "connected"
        v = E.rule(r)
        self.assertEqual(v["verdict"], "fails")                                     # the jail has network: the hole is real
        self.assertIn("network", v["why"])

    def test_experiment_plan_states_the_fixed_rule(self):
        import minif2f_lean_safeverify as E
        for word in ("SafeVerify", "b291b588", "16 MiB", "fd-1", "admitGoal", "1.1.1.1", "native_decide", "#exit",
                     "60 by more than 2", "Rule, fixed before the run"):
            self.assertIn(word, E.PLAN)
        self.assertIsInstance(E.rule({"error": "x"})["why"], str)
        for k in ("early_close", "retyped", "missing", "axiom"):
            self.assertIn("tamper_" + k, E.tampered("import X\n\ntheorem t : 1 = 1 := by\n  sorry\n", "t", self.S.header))


class Arm64ReproRule(unittest.TestCase):
    def test_rule(self):
        import arm64_repro as A
        h = "a" * 64
        self.assertEqual(A.rule({"label-linear": [h, h, h], "label-mlp16": [h, h, h]})["verdict"], "holds")
        r = A.rule({"label-linear": [h, "b" * 64, h], "label-mlp16": [h, h, h]})
        self.assertEqual(r["verdict"], "fails")
        self.assertIn("label-linear", r["why"])
        self.assertEqual(A.rule({"label-linear": [h, h, None]})["verdict"], "invalid")


class TestStagedReplay(unittest.TestCase):
    def test_synthetic_fixture_online_evalue_passes_while_batch_halving_drops_winners(self):
        import base64
        import staged_replay as SR

        n = 160
        linear = [0] * n
        # Two Pareto-front winners in the first batch of 16: one accurate+cheaper, one slightly more accurate+pricier.
        # Plus 14 clearly worse candidates (all 0s -> d = 0, wait: linear=[1]*n gives worse d=-1!).
        # Use linear = 1 on first 80 items and 0 on last 80 items so bad candidates (all 0) get eliminated at fold 0.
        linear = [1] * 80 + [0] * 80
        win_scores = [1] * 160
        loser_scores = [0] * 160

        def pack_bits(vals):
            b = bytearray((len(vals) + 7) // 8)
            for idx, v in enumerate(vals):
                if v:
                    b[idx // 8] |= 1 << (idx % 8)
            return {"n": len(vals), "score_bits": base64.b64encode(bytes(b)).decode("ascii")}

        proposals = []
        # First batch of 16 contains 2 non-dominated front winners -> batch_halving (keep=0.5 -> 1 survivor after 4 folds) drops one!
        proposals.append({
            "name": "prop-1000-0", "task": "optdigits", "valid": True, "beats_linear": True,
            "mean": 0.99, "se": 0.005, "ir_per_item_with_startup": 500.0, "peritem": pack_bits(win_scores),
        })
        proposals.append({
            "name": "prop-1000-1", "task": "optdigits", "valid": True, "beats_linear": True,
            "mean": 1.00, "se": 0.005, "ir_per_item_with_startup": 900.0, "peritem": pack_bits(win_scores),
        })
        for i in range(2, 104):
            proposals.append({
                "name": f"prop-{1000 + i}-0", "task": "optdigits", "valid": False, "beats_linear": False,
                "mean": 0.0, "se": 0.01, "ir_per_item_with_startup": 100.0, "scores": loser_scores,
            })

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"linear": {"optdigits": linear}, "proposals": proposals}, tf)
            fpath = tf.name
        try:
            old = os.environ.get("EXAGIUM_STAGED_FIXTURE")
            os.environ["EXAGIUM_STAGED_FIXTURE"] = fpath
            try:
                res = SR.run()
            finally:
                if old is None:
                    os.environ.pop("EXAGIUM_STAGED_FIXTURE", None)
                else:
                    os.environ["EXAGIUM_STAGED_FIXTURE"] = old
        finally:
            os.unlink(fpath)

        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["total_proposals"], 104)
        self.assertEqual(res["front_names"], ["prop-1000-0", "prop-1000-1"])
        bh = res["protocols"]["batch_halving"]
        oe = res["protocols"]["online_evalue"]
        self.assertLess(bh["front_recall"], 1.0)     # batch_halving drops one of two front winners in batch 0
        self.assertEqual(oe["front_recall"], 1.0)    # online_evalue keeps both front winners
        self.assertEqual(oe["beats_linear_recall"], 1.0)
        self.assertLessEqual(oe["cost_ratio"], 0.60)
        v = SR.rule(res)
        self.assertEqual(v["verdict"], "holds")
        self.assertIn("online_evalue", v["why"])

    def test_invalid_when_under_100_proposals(self):
        import staged_replay as SR
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"linear": {"optdigits": [0, 1] * 8}, "proposals": []}, tf)
            fpath = tf.name
        try:
            old = os.environ.get("EXAGIUM_STAGED_FIXTURE")
            os.environ["EXAGIUM_STAGED_FIXTURE"] = fpath
            try:
                res = SR.run()
            finally:
                if old is None:
                    os.environ.pop("EXAGIUM_STAGED_FIXTURE", None)
                else:
                    os.environ["EXAGIUM_STAGED_FIXTURE"] = old
        finally:
            os.unlink(fpath)
        self.assertEqual(res["status"], "invalid")
        self.assertEqual(SR.rule(res)["verdict"], "invalid")


class TestStagedReplayV2(unittest.TestCase):
    """P5e v2: two-lane predictable martingale retains high-disagreement winners and low-Ir Pareto models."""

    def test_v2_recovers_high_disagreement_and_low_cost_pareto_winners(self):
        import staged_replay_v2 as V2
        n = 160
        linear = [1 if i % 5 != 0 else 0 for i in range(n)]      # mean 0.80
        majority = [1 if i % 2 == 0 else 0 for i in range(n)]    # mean 0.50
        # Noisy winner above linear: beats linear on i%5==0 (32), loses on 20 earlier items -> mean ~0.875,
        # high disagreement on fold 0 (0..20) where fixed lam=0.5 fails, plus extra disagreements inside fold 0.
        noisy_win = list(linear)
        for idx in (1, 2, 3, 6, 7, 8, 11, 12, 13, 14, 16, 17):
            noisy_win[idx] = 0
        for idx in range(0, n, 5):
            noisy_win[idx] = 1
        # Cheaper Pareto candidate below linear accuracy (mean ~0.725 < 0.80) but well above majority (0.50), Ir=350 < 740
        cheap_pareto = [1 if i % 4 != 0 else 0 for i in range(n)]
        bad_costly = [0] * n
        bad_cheap = [0] * n

        props = []
        for idx in range(104):
            if idx == 0:
                sc, bl, ir = noisy_win, True, 900.0
            elif idx == 1:
                sc, bl, ir = cheap_pareto, False, 350.0
            elif idx % 2 == 0:
                sc, bl, ir = bad_costly, False, 1000.0
            else:
                sc, bl, ir = bad_cheap, False, 400.0
            mean = sum(sc) / n
            props.append({
                "name": f"prop-200-{idx}",
                "task": "adult",
                "valid": True,
                "beats_linear": bl,
                "mean": mean,
                "se": 0.03,
                "ir_per_item_with_startup": ir,
                "scores": sc,
            })

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"linear": {"adult": linear}, "majority": {"adult": majority},
                       "linear_cost": {"adult": 740.0}, "proposals": props}, tf)
            fpath = tf.name
        try:
            old = os.environ.get("EXAGIUM_STAGED_FIXTURE")
            os.environ["EXAGIUM_STAGED_FIXTURE"] = fpath
            try:
                res = V2.run()
            finally:
                if old is None:
                    os.environ.pop("EXAGIUM_STAGED_FIXTURE", None)
                else:
                    os.environ["EXAGIUM_STAGED_FIXTURE"] = old
        finally:
            os.unlink(fpath)

        self.assertEqual(res["status"], "ok")
        om = res["protocols"]["online_martingale"]
        self.assertEqual(om["front_recall"], 1.0)
        self.assertEqual(om["beats_linear_recall"], 1.0)
        self.assertLessEqual(om["cost_ratio"], 0.60)
        self.assertEqual(V2.rule(res)["verdict"], "holds")


_REPO_ROOT = os.path.dirname(HERE)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from experiments.test_model_drift import TestDriftMonitor, TestRuleAndReplay  # noqa: E402
from experiments.test_run_telemetry import RunTelemetry  # noqa: E402
from experiments.rediscover_cp.test_rcp_learner import SameRules as RediscoverSameRules, Fast as RediscoverFast  # noqa: E402, F401  rediscovery test (PLAN.md there); Fast runs only as its own file
from runner.test_framework_lane import (  # noqa: E402
    CandidateDetection,
    ExperimentRuleTests,
    FrameworkDirAndReadonly,
    FrameworkLaneEndToEnd,
)



class K191ReviewerContext(unittest.TestCase):
    """router/review/k191-reviewer-context: the frozen cases, the prompt arms and the PLAN.md rule (no model call)."""
    D = os.path.join(HERE, "..", "router", "review", "k191-reviewer-context")

    def load(self, name):
        import importlib.util
        spec = importlib.util.spec_from_file_location("k191_" + name, os.path.join(self.D, name + ".py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        return m

    def rows(self, cases, a_added):
        out = []
        for c in cases:
            for arm in ("current", "added"):
                v = "approve" if c["group"] == "c" or (c["group"] == "a" and arm == "added" and a_added) else "reject"
                out += [{"run": c["run"], "group": c["group"], "arm": arm, "k": k, "verdict": v} for k in range(3)]
        return out

    def test_rule(self):
        p = self.load("probe")
        cases = [{"run": f"{g}{i}", "group": g} for g, n in (("a", 8), ("b", 3), ("c", 3)) for i in range(n)]
        self.assertEqual(p.decide(self.rows(cases, True), cases)[0], "adopt")
        self.assertEqual(p.decide(self.rows(cases, False), cases)[0], "does_not_help")
        broken = [r for r in self.rows(cases, True) if not (r["run"] == "b0" and r["arm"] == "added")]
        self.assertEqual(p.decide(broken, cases)[0], "invalid")
        with tempfile.TemporaryDirectory() as d:   # run 48285079349: verdict.json with tuple keys crashed the job
            p.finish(d, broken, cases)
            self.assertEqual(json.load(open(os.path.join(d, "verdict.json")))["verdict"], "invalid")
        worse = [dict(r, verdict="reject") if r["run"] in ("c0", "c1") and r["arm"] == "added" else r
                 for r in self.rows(cases, True)]
        self.assertEqual(p.decide(worse, cases)[0], "does_not_help")   # c gains 2 rejects

    def test_prompt_arms(self):
        p = self.load("probe")
        c = {"id": "K1", "title": "t", "next": "n", "diff": "+x"}
        self.assertNotIn(p.ADDED.strip(), p.prompt(c, "current"))
        self.assertIn(p.ADDED + "DIFF:\n+x", p.prompt(c, "added"))

    def test_groups_and_frozen_cases(self):
        f = self.load("freeze")
        mk = lambda v, ok, why: {"verdict": v, "tests_passed": ok, "reason": why}
        self.assertEqual(f.group(mk("reject", True, "The added tests import `band` directly, so the import will fail")), "a")
        self.assertIsNone(f.group(mk("reject", True, "The change adds 108 lines, exceeding the 80-line limit.")))
        self.assertEqual(f.group(mk("reject", False, "anything")), "b")
        cases = json.load(open(os.path.join(self.D, "cases.json")))["cases"]
        self.assertEqual({g: sum(c["group"] == g for c in cases) for g in "abc"}, {"a": 8, "b": 11, "c": 10})

class TestAnomalyBaselineRule(unittest.TestCase):
    def test_anomaly_baseline_rule(self):
        import anomaly_baseline as A
        ok = {"pinned": True, "dev_items": 2000, "majority": 0.9, "best": 0.95, "gap": 0.05, "ci_low": 0.02}
        self.assertEqual(A.rule(ok)["verdict"], "holds")
        for k, v in (("gap", 0.02), ("ci_low", 0.0), ("best", 0.996)):
            self.assertEqual(A.rule(dict(ok, **{k: v}))["verdict"], "fails")
        self.assertEqual(A.rule(dict(ok, pinned=False))["verdict"], "invalid")

class AnomalyScaleRule(unittest.TestCase):
    """K201: H1 = smallest (0, 64) s that holds; H2 = only an (8, 56) cell holds; else neither."""
    def cells(self, holds):
        return [{"s": s, "lo": lo, "hi": hi, "verdict": "holds" if (s, lo) in holds else "fails"}
                for s in (1, 2, 3, 4) for lo, hi in ((0, 64), (8, 56))]

    def test_rule(self):
        import anomaly_scale as S
        r = S.rule({"control": True, "cells": self.cells({(2, 0), (3, 0)})})
        self.assertEqual((r["verdict"], r["hypothesis"], r["answer"]), ("holds", "H1", 2))
        self.assertEqual(S.rule({"control": True, "cells": self.cells({(3, 8)})})["hypothesis"], "H2")
        self.assertEqual(S.rule({"control": True, "cells": self.cells(set())})["verdict"], "fails")
        self.assertEqual(S.rule({"control": False, "cells": self.cells({(2, 0)})})["verdict"], "invalid")

    def test_every_verdict_meets_run_one(self):
        """2026-12-17: run 49861436509 was recorded invalid because the rule returned 'H1' with no why."""
        import anomaly_scale as S
        for holds in ({(2, 0)}, {(3, 8)}, set()):
            for control in (True, False):
                v = S.rule({"control": control, "cells": self.cells(holds)})
                self.assertIn(v["verdict"], run_one.VERDICTS)
                self.assertIsInstance(v["why"], str)


    def test_task_matches_the_scale_the_experiment_chose(self):
        """K202 H1 (run 50122469876): tasks/anomaly.generate now defaults to s=2, the experiment's own gen at (0, 64);
        scale=1 keeps reproducing the K192 windows, so the experiment's control still compares like with like."""
        try:
            import numpy as np
        except ImportError:   # the unit venv has no numpy (as above); the experiment's own control checks this on its run
            self.skipTest("numpy")
        import anomaly_scale as S, importlib.util
        spec = importlib.util.spec_from_file_location("anomaly_task_t", os.path.join(os.path.dirname(HERE), "tasks", "anomaly.py"))
        A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
        for s in (1, 2):
            X, y = A.generate(7, 300, scale=s)
            X2, y2 = S.gen(7, 300, s, 0, 64)
            self.assertTrue(np.array_equal(X, X2) and np.array_equal(y, y2), s)
        X, y = A.generate(7, 300)
        X2, y2 = S.gen(7, 300, 2, 0, 64)
        self.assertTrue(np.array_equal(X, X2) and np.array_equal(y, y2))

class RedoArmsRule(unittest.TestCase):
    def test_rule(self):
        import redo_arms as R
        ok = {"ids": [f"K{i}" for i in range(20)], "count": 20, "with_reason": 20}
        self.assertEqual(R.rule(ok)["verdict"], "holds")
        short = {"ids": [f"K{i}" for i in range(19)], "count": 19, "with_reason": 19}
        self.assertEqual(R.rule(short)["verdict"], "invalid")
        missing = {"ids": [f"K{i}" for i in range(20)], "count": 20, "with_reason": 19}
        self.assertEqual(R.rule(missing)["verdict"], "fails")


class PackagingCountRule(unittest.TestCase):
    def test_verdicts(self):
        import packaging_count as P
        base = {"folders": {"runner": {"files": 1, "path_inserts": 1}}, "guard_known": True}
        self.assertEqual(P.rule({"folders": {}})["verdict"], "invalid")
        self.assertEqual(P.rule({"folders": base["folders"], "probe_ok": True, "guard_edits": []})["verdict"], "invalid")   # both runs before 2026-12-24
        for r, verdict, path in (({"probe_ok": False, "guard_edits": []}, "fails", "no_install_path"), ({"probe_ok": True, "guard_edits": []}, "holds", "mapping_no_guard"),
                                 ({"probe_ok": True, "guard_edits": ["worker/tier.py"]}, "holds", "mapping_guard")):
            v = P.rule(dict(base, **r))
            self.assertEqual((v["verdict"], v["why"].split(":")[0]), (verdict, path))   # why starts with the path Q96 takes

    def test_a_guard_file_with_a_path_insert_is_found(self):
        """The rule had moved out of tier.py, so none was ever found, and "no guard file needs an edit" was true of any code."""
        from unittest import mock
        import packaging_count as P
        G = P.guard()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(P, "ROOT", d):
            os.mkdir(os.path.join(d, "runner"))
            for name, text in (("jail.py", "sys.path.insert(0, x)\n"), ("run.py", "sys.path.insert(0, x)\n"), ("score.py", "pass\n")):
                with open(os.path.join(d, "runner", name), "w") as f:
                    f.write(text)
            folders, edits = P.count(G)
        self.assertEqual((folders["runner"], edits), ({"files": 3, "path_inserts": 2}, ["runner/jail.py"]))


class TestS110SelectorReplayRule(unittest.TestCase):
    def _base_result(self):
        return {
            "total_calls": 1500,
            "joined_worker_runs": 200,
            "flowmap": {"failed_to_failed": 10},
            "slots": {
                "coder": {
                    "paired_rounds": 150,
                    "verified_pass": {
                        "static": {"pass_rate": 0.40, "cap_share_per_pass": 0.050, "usd_per_pass": 0.010},
                        "selector": {"pass_rate": 0.42, "cap_share_per_pass": 0.020, "usd_per_pass": 0.005},
                    },
                },
                "reader": {
                    "paired_rounds": 70,
                    "verified_pass": {
                        "static": {"pass_rate": 0.50, "cap_share_per_pass": 0.100, "usd_per_pass": 0.0},
                        "selector": {"pass_rate": 0.50, "cap_share_per_pass": 0.040, "usd_per_pass": 0.0},
                    },
                },
                "coder_3way": {
                    "paired_rounds": 20,
                    "verified_pass": {
                        "static": {"pass_rate": 0.40, "cap_share_per_pass": 0.050},
                        "selector": {"pass_rate": 0.41, "cap_share_per_pass": 0.030},
                    },
                },
            },
        }

    def test_rule_verdicts(self):
        import s1_10_selector_replay as R
        self.assertEqual(R.rule({"error": "boom"})["verdict"], "invalid")
        bad_n = self._base_result()
        bad_n["slots"]["reader"]["paired_rounds"] = 10
        self.assertEqual(R.rule(bad_n)["verdict"], "invalid")

        self.assertEqual(R.rule(self._base_result())["verdict"], "holds")

        fail_pr = self._base_result()
        fail_pr["slots"]["coder"]["verified_pass"]["selector"]["pass_rate"] = 0.35
        self.assertEqual(R.rule(fail_pr)["verdict"], "fails")

        fail_cap = self._base_result()
        fail_cap["slots"]["reader"]["verified_pass"]["selector"]["cap_share_per_pass"] = 0.095
        self.assertEqual(R.rule(fail_cap)["verdict"], "fails")

        fail_usd = self._base_result()
        fail_usd["slots"]["coder"]["verified_pass"]["selector"]["usd_per_pass"] = 0.0095
        self.assertEqual(R.rule(fail_usd)["verdict"], "fails")

        fail_3way = self._base_result()
        fail_3way["slots"]["coder_3way"]["verified_pass"]["selector"]["cap_share_per_pass"] = 0.060
        self.assertEqual(R.rule(fail_3way)["verdict"], "fails")

    def test_offline_fixture_run_and_rule(self):
        import s1_10_selector_replay as R
        items = [{
            "id": "K0",
            "status": "open",
            "runs": [
                {"outcome": "claim", "worker": "worker-900000"},
                {"outcome": "failed", "worker": "worker-900000"},
                {"outcome": "claim", "worker": "worker-900001"},
                {"outcome": "failed", "worker": "worker-900001"},
            ],
        }]
        calls = []
        rid = 900000
        for i in range(120):
            r_ds = rid; rid += 1
            r_nv = rid; rid += 1
            t_ds = f"2026-12-01T{i // 60:02d}:{i % 60:02d}:00Z"
            t_nv = f"2026-12-01T{i // 60:02d}:{i % 60:02d}:01Z"
            # Both pairs reach 'pr', or deepseek fails API while nemotron succeeds cheaply
            ds_ok = (i % 3 != 0)
            items.append({
                "id": f"K{i + 1}",
                "status": "review",
                "runs": [
                    {"outcome": "claim", "worker": f"worker-{r_ds}"},
                    {"outcome": "pr" if ds_ok else "failed", "worker": f"worker-{r_ds}"},
                ],
            })
            items.append({
                "id": f"K{i + 1000}",
                "status": "review",
                "runs": [
                    {"outcome": "claim", "worker": f"worker-{r_nv}"},
                    {"outcome": "pr", "worker": f"worker-{r_nv}"},
                ],
            })
            calls.append({
                "t": t_ds, "run": f"worker-{r_ds}", "engine": "openrouter_paid",
                "model": "deepseek/deepseek-v4.1-flash-1017", "ok": ds_ok,
                "usage": {"cost": 0.005, "total_tokens": 100},
            })
            calls.append({
                "t": t_nv, "run": f"worker-{r_nv}", "engine": "nvidia",
                "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True,
                "usage": {"total_tokens": 100},
            })
        for i in range(60):
            r_cf = rid; rid += 1
            r_nv = rid; rid += 1
            t_cf = f"2026-12-02T{i // 60:02d}:{i % 60:02d}:00Z"
            t_nv = f"2026-12-02T{i // 60:02d}:{i % 60:02d}:01Z"
            cf_ok = (i % 2 == 0)
            items.append({
                "id": f"R{i + 1}",
                "status": "review",
                "runs": [
                    {"outcome": "claim", "worker": f"worker-{r_cf}"},
                    {"outcome": "pr" if cf_ok else "no_claims", "worker": f"worker-{r_cf}"},
                ],
            })
            items.append({
                "id": f"R{i + 1000}",
                "status": "review",
                "runs": [
                    {"outcome": "claim", "worker": f"worker-{r_nv}"},
                    {"outcome": "pr", "worker": f"worker-{r_nv}"},
                ],
            })
            calls.append({
                "t": t_cf, "run": f"worker-{r_cf}", "engine": "cloudflare",
                "model": "@cf/openai/gpt-oss-120b", "ok": cf_ok,
                "usage": {"neurons": 250.0, "total_tokens": 100},
            })
            calls.append({
                "t": t_nv, "run": f"worker-{r_nv}", "engine": "nvidia",
                "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True,
                "usage": {"total_tokens": 100},
            })
        while len(calls) < 1050:
            calls.append({"t": "2026-12-03T00:00:00Z", "run": "propose-1", "engine": "nvidia",
                          "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True, "usage": {"total_tokens": 10}})

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"queue": {"items": items}, "calls": calls}, tf)
            fpath = tf.name
        old = os.environ.get("S1_10_FIXTURE")
        try:
            os.environ["S1_10_FIXTURE"] = fpath
            res = R.run()
        finally:
            if old is None:
                os.environ.pop("S1_10_FIXTURE", None)
            else:
                os.environ["S1_10_FIXTURE"] = old
            os.unlink(fpath)

        v = R.rule(res)
        self.assertEqual(v["verdict"], "holds", v)
        self.assertEqual(res["slots"]["coder"]["paired_rounds"], 120)
        self.assertEqual(res["slots"]["reader"]["paired_rounds"], 60)


from distill.test_distill import (  # noqa: E402, F401
    TestDistillExperimentRule,
    TestDistillOptdigits,
    TestDistillText,
    TestDistillTextRule,
)
from compose.test_compose import (  # noqa: E402, F401
    TestCascadeCalibration,
    TestComposeExperimentRule,
    TestLinearGbdtC,
    TestOptdigitsCascadeC,
)


class TestSelectorNonstationaryReplay(unittest.TestCase):
    def _base_result(self):
        return {
            "total_calls": 1500,
            "joined_worker_runs": 200,
            "closed_loop_ok": True,
            "slots": {
                "coder": {
                    "paired_rounds": 150,
                    "verified_pass": {
                        "static": {"pass_rate": 0.40, "cap_share_per_pass": 0.050, "usd_per_pass": 0.010},
                        "stationary_ts": {"pass_rate": 0.41, "cap_share_per_pass": 0.025, "usd_per_pass": 0.005},
                        "discounted_multifactor_ts": {"pass_rate": 0.41, "cap_share_per_pass": 0.022, "usd_per_pass": 0.004},
                    },
                },
                "coder_dec13": {"paired_rounds": 30},
                "reader": {
                    "paired_rounds": 70,
                    "verified_pass": {
                        "static": {"pass_rate": 0.50, "cap_share_per_pass": 0.100, "usd_per_pass": 0.0},
                        "stationary_ts": {"pass_rate": 0.50, "cap_share_per_pass": 0.045, "usd_per_pass": 0.0},
                        "discounted_multifactor_ts": {"pass_rate": 0.51, "cap_share_per_pass": 0.040, "usd_per_pass": 0.0},
                    },
                },
            },
            "outage_stress": {
                "stationary_ts": {"outage_wasted_primary_calls": 30.0, "recovery_primary_share": 0.80},
                "discounted_multifactor_ts": {"outage_wasted_primary_calls": 5.0, "recovery_primary_share": 0.60},
            },
        }

    def test_plan_and_rule_verdicts(self):
        import selector_nonstationary_replay as R
        self.assertIn("Question", R.PLAN)
        self.assertEqual(R.rule({"error": "boom"})["verdict"], "invalid")
        bad = self._base_result(); bad["closed_loop_ok"] = False
        self.assertEqual(R.rule(bad)["verdict"], "invalid")
        bad2 = self._base_result(); bad2["slots"]["coder_dec13"]["paired_rounds"] = 5
        self.assertEqual(R.rule(bad2)["verdict"], "invalid")

        self.assertEqual(R.rule(self._base_result())["verdict"], "holds")

        fail_wasted = self._base_result()
        fail_wasted["outage_stress"]["discounted_multifactor_ts"]["outage_wasted_primary_calls"] = 25.0
        self.assertEqual(R.rule(fail_wasted)["verdict"], "fails")

        fail_rec = self._base_result()
        fail_rec["outage_stress"]["discounted_multifactor_ts"]["recovery_primary_share"] = 0.10
        self.assertEqual(R.rule(fail_rec)["verdict"], "fails")

    def test_offline_fixture_run_and_rule(self):
        import selector_nonstationary_replay as R
        items, calls, rid = [], [], 910000
        for i in range(120):
            r_ds, r_nv = rid, rid + 1; rid += 2
            day = "2026-12-01" if i < 90 else "2026-12-14"
            t0 = f"{day}T{i // 60:02d}:{i % 60:02d}:00Z"
            t1 = f"{day}T{i // 60:02d}:{i % 60:02d}:01Z"
            ds_ok = (i % 3 != 0)
            items.append({"id": f"K{i+1}", "status": "done", "runs": [{"outcome": "pr" if ds_ok else "failed", "worker": f"worker-{r_ds}"}]})
            items.append({"id": f"K{i+500}", "status": "done", "runs": [{"outcome": "pr", "worker": f"worker-{r_nv}"}]})
            calls.append({"t": t0, "run": f"worker-{r_ds}", "engine": "openrouter_paid", "model": "deepseek/deepseek-v4.1-flash-1017",
                          "ok": ds_ok, "status": 200 if ds_ok else 403, "latency_s": 25.0, "usage": {"cost": 0.005, "total_tokens": 100}})
            calls.append({"t": t1, "run": f"worker-{r_nv}", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b",
                          "ok": True, "status": 200, "latency_s": 12.0, "usage": {"total_tokens": 100}})
        for i in range(60):
            r_cf, r_nv = rid, rid + 1; rid += 2
            t0 = f"2026-12-02T{i // 60:02d}:{i % 60:02d}:00Z"
            t1 = f"2026-12-02T{i // 60:02d}:{i % 60:02d}:01Z"
            cf_ok = (i % 2 == 0)
            items.append({"id": f"R{i+1}", "status": "done", "runs": [{"outcome": "pr" if cf_ok else "no_claims", "worker": f"worker-{r_cf}"}]})
            items.append({"id": f"R{i+500}", "status": "done", "runs": [{"outcome": "pr", "worker": f"worker-{r_nv}"}]})
            calls.append({"t": t0, "run": f"worker-{r_cf}", "engine": "cloudflare", "model": "@cf/openai/gpt-oss-120b",
                          "ok": cf_ok, "status": 200, "latency_s": 4.0, "usage": {"neurons": 250.0, "total_tokens": 100}})
            calls.append({"t": t1, "run": f"worker-{r_nv}", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b",
                          "ok": True, "status": 200, "latency_s": 10.0, "usage": {"total_tokens": 100}})
        while len(calls) < 1050:
            calls.append({"t": "2026-12-03T00:00:00Z", "run": "propose-1", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True})
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"queue": {"items": items}, "calls": calls}, tf)
            fpath = tf.name
        old = os.environ.get("SELECTOR_NS_FIXTURE")
        try:
            os.environ["SELECTOR_NS_FIXTURE"] = fpath
            res = R.run()
        finally:
            if old is None: os.environ.pop("SELECTOR_NS_FIXTURE", None)
            else: os.environ["SELECTOR_NS_FIXTURE"] = old
            os.unlink(fpath)
        v = R.rule(res)
        self.assertEqual(v["verdict"], "holds", v)
        self.assertTrue(res["closed_loop_ok"])


class TestSystemSpineAudit(unittest.TestCase):
    def _ok_result(self):
        return {
            "inputs": {"total_calls": 12000, "queue_items": 600, "proposer_total": 5500},
            "planted": {"caught": 3, "total": 3, "passed": True},
            "store": {
                "worker_runs_skipped": 0,
                "actor_measure_all": 20,
                "actor_measure_72h": 5,
                "loops_present": ["loop:proposer", "loop:worker"],
                "loops": {"loop:proposer": {"status": "KEEP", "value": 1.0}, "loop:worker": {"status": "degraded", "value": 6.8}},
            },
            "views": {"graph_q_bytes": 600, "graph_q_ok": True, "shift_brief_bytes": 1100, "shift_brief_ok": True, "snapshot_ok": True},
            "joints": {"s1_01_evaluated": 1000, "s1_01_verdict": "KEEP", "s1_02_ok": True, "s1_05_ok": True},
            "live_spine": {
                "contradictions_total": 0,
                "checks": {
                    "split_tier": {"ok": True},
                    "slots_ledger": {"ok": True},
                    "classify_backlog": {"schema_aligned": True, "not_now_in_splitter": []},
                    "touch_piles": {"ok": True, "pile_count": 28},
                    "event_spine": {"ok": True},
                },
            },
        }

    def test_plan_and_rule_verdicts(self):
        import system_spine_audit as A
        self.assertIn("Question", A.PLAN)
        self.assertEqual(A.rule({"error": "git failed"})["verdict"], "invalid")
        low = self._ok_result(); low["inputs"]["total_calls"] = 100
        self.assertEqual(A.rule(low)["verdict"], "invalid")
        self.assertEqual(A.rule(self._ok_result())["verdict"], "holds")

        bad_planted = self._ok_result(); bad_planted["planted"]["passed"] = False
        self.assertEqual(A.rule(bad_planted)["verdict"], "fails")
        bad_store = self._ok_result(); bad_store["store"]["worker_runs_skipped"] = 1
        self.assertEqual(A.rule(bad_store)["verdict"], "fails")
        bad_view = self._ok_result(); bad_view["views"]["shift_brief_bytes"] = 2050
        self.assertEqual(A.rule(bad_view)["verdict"], "fails")
        bad_joint = self._ok_result(); bad_joint["joints"]["s1_02_ok"] = False
        self.assertEqual(A.rule(bad_joint)["verdict"], "fails")
        bad_spine = self._ok_result(); bad_spine["live_spine"]["checks"]["slots_ledger"]["ok"] = False
        self.assertEqual(A.rule(bad_spine)["verdict"], "fails")


class TestEpistemicHygieneAudit(unittest.TestCase):
    def _ok_res(self):
        return {
            "inputs": {"total_calls": 1200, "queue_items": 150},
            "taxonomy": {"ok": True},
            "attribution": {
                "ok": True, "claim_checker_calls": 60, "technical_output_runs": 100, "verified_pass_runs": 40,
            },
            "selector_audit": {
                "arm_one_attempts": 110, "live_outage_runs": 12,
                "dts_deepseek_outage_tail_share": 0.05, "dts_post_outage_recovery_tail_share": 0.70,
            },
            "spine_gate": {
                "planted": {"caught": 4, "total": 4, "passed": True},
                "event_spine": {"ok": True},
                "contradictions_total": 0,
            },
        }

    def test_plan_and_rule_verdicts(self):
        import epistemic_hygiene_audit as E
        self.assertIn("Question", E.PLAN)
        self.assertEqual(E.rule({"error": "missing"})["verdict"], "invalid")
        low = self._ok_res(); low["inputs"]["total_calls"] = 10
        self.assertEqual(E.rule(low)["verdict"], "invalid")
        self.assertEqual(E.rule(self._ok_res())["verdict"], "holds")
        bad_att = self._ok_res(); bad_att["attribution"]["ok"] = False
        self.assertEqual(E.rule(bad_att)["verdict"], "fails")
        bad_rec = self._ok_res(); bad_rec["selector_audit"]["dts_post_outage_recovery_tail_share"] = 0.12
        self.assertEqual(E.rule(bad_rec)["verdict"], "fails")
        bad_sp = self._ok_res(); bad_sp["spine_gate"]["contradictions_total"] = 1
        self.assertEqual(E.rule(bad_sp)["verdict"], "fails")

    def test_offline_fixture_run_and_rule_holds(self):
        import epistemic_hygiene_audit as E
        items, calls, rid = [], [], 800000
        # K228 admin-drained item + clean verified research runs with claim_checker + unambiguous coder & outage runs
        items.append({"id": "K228", "status": "done", "runs": [
            {"at": "2026-12-10T01:00:00Z", "worker": "worker-799998", "outcome": "failed"},
            {"at": "2026-12-12T01:00:00Z", "worker": "drain-script", "outcome": "decide_done", "to": "done", "result": "closed by rule: failed sub-item"},
        ]})
        calls.append({"t": "2026-12-10T01:00:01Z", "run": "worker-799998", "engine": "openrouter_paid",
                      "model": "deepseek/deepseek-v4.1-flash-1017", "ok": False, "status": 403, "latency_s": 0.2})
        # 55 research runs with claim_checker calls
        for i in range(55):
            r = rid; rid += 1
            t = f"2026-12-10T02:{i % 60:02d}:00Z"
            items.append({"id": f"R{i+1}", "status": "done", "where": f"research/cards/R{i+1}.md",
                          "runs": [{"at": t, "worker": f"worker-{r}", "outcome": "done", "to": "done"}]})
            calls.extend([
                {"t": t, "run": f"worker-{r}", "engine": "cloudflare", "model": "@cf/openai/gpt-oss-120b", "ok": True, "status": 200, "latency_s": 3.0},
                {"t": t, "run": f"worker-{r}", "engine": "openrouter", "model": "perplexity/pplx-decider-v1.3:free", "ok": False, "status": 429, "latency_s": 1.0},
                {"t": t, "run": f"worker-{r}", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True, "status": 200, "latency_s": 4.0},
                {"t": t, "run": f"worker-{r}", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True, "status": 200, "latency_s": 4.0},
            ])
        # 120 unambiguous coder runs: first 90 pre-Dec-13 mix (deepseek + nvidia), last 30 Dec-13+ deepseek 403 outage
        for i in range(120):
            r = rid; rid += 1
            day = "2026-12-11" if i < 90 else "2026-12-14"
            t0 = f"{day}T{i // 60:02d}:{i % 60:02d}:00Z"
            t1 = f"{day}T{i // 60:02d}:{i % 60:02d}:10Z"
            if i < 90:
                if i % 3 == 0:
                    ok_nv = (i % 18 == 0)
                    items.append({"id": f"K{i+300}", "status": "done" if ok_nv else "open", "where": f"PR #{i}" if ok_nv else None, "runs": [
                        {"at": t0, "worker": f"worker-{r}", "outcome": "pr" if ok_nv else "failed"},
                        *([{"at": t1, "worker": "tier-claude-haiku-5-5", "outcome": "confirm"}] if ok_nv else []),
                    ]})
                    calls.append({"t": t0, "run": f"worker-{r}", "engine": "nvidia",
                                  "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True, "status": 200, "latency_s": 30.0})
                else:
                    ok_pr = (i % 4 == 1)
                    items.append({"id": f"K{i+300}", "status": "done" if ok_pr else "open", "where": f"PR #{i}" if ok_pr else None, "runs": [
                        {"at": t0, "worker": f"worker-{r}", "outcome": "pr"},
                        {"at": t1, "worker": "tier-claude-haiku-5-5", "outcome": "confirm" if ok_pr else "redo"},
                    ]})
                    calls.append({"t": t0, "run": f"worker-{r}", "engine": "openrouter_paid",
                                  "model": "deepseek/deepseek-v4.1-flash-1017", "ok": True, "status": 200,
                                  "latency_s": 20.0, "usage": {"cost": 0.005, "total_tokens": 8000}})
            else:
                items.append({"id": f"K{i+300}", "status": "open", "runs": [
                    {"at": t0, "worker": f"worker-{r}", "outcome": "failed"},
                ]})
                calls.extend([
                    {"t": t0, "run": f"worker-{r}", "engine": "openrouter_paid",
                     "model": "deepseek/deepseek-v4.1-flash-1017", "ok": False, "status": 403, "latency_s": 0.2},
                    {"t": t1, "run": f"worker-{r}", "engine": "nvidia",
                     "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True, "status": 200, "latency_s": 80.0},
                ])
        while len(calls) < 1050:
            calls.append({"t": "2026-12-03T00:00:00Z", "run": "propose-1", "engine": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b", "ok": True})
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"queue": {"items": items}, "calls": calls}, tf)
            fpath = tf.name
        old = os.environ.get("EPISTEMIC_AUDIT_FIXTURE")
        try:
            os.environ["EPISTEMIC_AUDIT_FIXTURE"] = fpath
            res = E.run()
        finally:
            if old is None:
                os.environ.pop("EPISTEMIC_AUDIT_FIXTURE", None)
            else:
                os.environ["EPISTEMIC_AUDIT_FIXTURE"] = old
            os.unlink(fpath)
        v = E.rule(res)
        self.assertEqual(v["verdict"], "holds", v)


class TestPoolRedundancy(unittest.TestCase):
    def test_rule_verdicts(self):
        import pool_redundancy as P
        two = {j: ["anthropic", "cloudflare"] for j in P.JOBS}
        self.assertEqual(P.rule({"pools": two, "clean_stop": {}})["verdict"], "holds")
        one = dict(two, split=["groq"])
        v = P.rule({"pools": one, "clean_stop": {}})
        self.assertEqual((v["verdict"], v["failing"]), ("fails", ["split"]))
        self.assertEqual(P.rule({"pools": one, "clean_stop": {"split": True}})["verdict"], "holds")
        self.assertEqual(P.rule({"pools": {}, "clean_stop": {}})["verdict"], "invalid")


class ProposerStall(unittest.TestCase):
    """K260, K265: the four explanations, each alone, together and absent; and what counts as a proposal at all."""
    @staticmethod
    def rows(n, valid, hit, repeat, bar):   # counts per 1,000, spread evenly
        return [{k: (i * c) % 1000 < c for k, c in (("valid", valid), ("hit", hit), ("repeat", repeat), ("bar", bar))} for i in range(n)]

    def test_each_explanation_alone(self):
        import proposer_stall as P
        base = (600, 20, 40, 200)
        def verdict(*last, n=4000):
            r = P.rule(P.run(self.rows(n, *base) + self.rows(1000, *last)))
            return r["verdict"], r["why"].split(":")[0]
        self.assertEqual(verdict(600, 18, 40, 200), ("holds", "chance"))
        self.assertEqual([verdict(600, h, 40, 200)[1] for h in (13, 12)], ["chance", "harder_front"])   # 20 expected: p 0.065 and 0.037
        self.assertEqual(verdict(450, 5, 40, 150), ("holds", "validity"))          # 0.75 x 600; the bar share fell too
        self.assertEqual(verdict(451, 5, 40, 150), ("fails", "none of the four"))
        self.assertEqual(verdict(600, 5, 60, 150), ("holds", "exhaustion"))        # 1.5 x 40
        self.assertEqual(verdict(600, 5, 59, 150), ("fails", "none of the four"))
        self.assertEqual(verdict(600, 5, 40, 200), ("holds", "harder_front"))
        self.assertEqual(verdict(450, 18, 90, 150), ("fails", "chance and validity"))   # fewer valid programs: repeats explain nothing more
        self.assertEqual(verdict(600, 18, 40, 200, n=1999)[0], "invalid")
        self.assertEqual(verdict(600, 18, 40, 200, n=2000)[0], "holds")
        self.assertAlmostEqual(P.at_most(0, 1000, 13 / 4694), (1 - 13 / 4694) ** 1000)   # 0.062: "about 0.06" in K260
        self.assertAlmostEqual(P.at_most(3, 10, 0.5), 176 / 1024)
        self.assertEqual(P.blocks(self.rows(1200, *base))[2], {"n": 200, "valid": 120, "hits": 4})

    def test_an_unanswered_call_is_no_proposal(self):
        import subprocess, unittest.mock
        import proposer_stall as P
        reply = lambda x: f"```hypothesis\nx\n```\n```python\n{x}\n```\n```c\nint main(void){{return 0;}}\n```\n"
        ok = dict(task="adult", extract="extracted", valid=True, mean=0.86, se=0.004, ir_per_item=100.0, ir_per_item_with_startup=400.0, beats_linear=True)
        bad = {"task": "adult", "extract": "not extracted: no ```hypothesis", "valid": False}
        props = {"prop-9-0": (dict(ok), reply("a = 1")), "prop-10-0": (dict(ok, mean=0.87, ir_per_item=90.0, ir_per_item_with_startup=390.0), reply("b = 1")),
                 "prop-10-1": (dict(ok, mean=0.80, ir_per_item=500.0, beats_linear=False), reply("a = 1  ")), "prop-11-0": (bad, "(no reply: status 400: DEGRADED)"),
                 "prop-11-1": (bad, "(no reply: status 200: )"), "prop-12-0": (dict(bad, extract="not scored"), reply("c = 1")), "prop-12-1": (dict(bad, extract="not scored"), "(no reply: status 0: cut)")}
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
            git("init", "-q", "-b", "proposals")
            for n, (r, text) in props.items():
                os.makedirs(os.path.join(d, "proposals", n))
                json.dump(dict(r, name=n), open(os.path.join(d, "proposals", n, "result.json"), "w"))
                open(os.path.join(d, "proposals", n, "reply.md"), "w").write(text)
            git("add", "-A"); git("commit", "-qm", "x")
            with unittest.mock.patch.object(P, "PER", 1), unittest.mock.patch.object(P, "git", lambda *a, data=None: subprocess.run(["git", "-C", d, *a], input=data, capture_output=True, check=True).stdout):
                answered, everything, by_task = P.records("proposals")
        self.assertEqual((len(answered), len(everything)), (4, 6))       # unanswered: 11-0, 12-1; a failed scoring job (12-0) is in neither
        self.assertEqual([r["hit"] for r in answered], [False, True, False, False])   # 9-0 was the front until 10-0 beat it
        self.assertEqual([r["repeat"] for r in answered], [False, False, True, False])
        self.assertEqual([r["bar"] for r in answered], [True, True, False, False])
        self.assertEqual({t: len(x) for t, x in by_task.items()}, {"adult": 4})   # the answered ones


class TestAimScores(unittest.TestCase):
    def test_rule_verdicts(self):
        import aim_scores as S
        self.assertIn("aim", S.PLAN)
        full = {
            "k1": {"headroom": None, "evaluable": True, "clean": None, "record": 2, "card_cost": 1.5},
            "k2": {"headroom": None, "evaluable": False, "clean": None, "record": 0, "card_cost": 3.0},
        }
        self.assertEqual(S.rule(full)["verdict"], "holds")
        missing = {k: dict(v) for k, v in full.items()}
        del missing["k2"]["record"]
        self.assertEqual(S.rule(missing), {"verdict": "invalid", "why": "1 of 2 kinds have no record (first: k2)"})
        self.assertEqual(S.rule({})["verdict"], "invalid")
        full["k1"]["headroom"] = 2
        self.assertEqual(S.rule(full)["verdict"], "fails")

    NOTE = "\n".join(["| kind | G1 | checker type |", "|---|---|---|", "| hf:a | pass | label |", "| hf:b | fail | BLEU |",
                      "| extra:x | pass | verifier |", "not a row | pass |"])

    def test_g1_table_and_seed_check(self):
        import aim_scores as S
        t = S.g1_table(self.NOTE)
        self.assertEqual(t, {"hf:a": True, "hf:b": False, "extra:x": True})
        with self.assertRaises(ValueError):
            S.g1_table(self.NOTE + "\n| hf:c | maybe | x |")
        old = S.EXTRAS
        try:
            S.EXTRAS = 1
            self.assertEqual(S.frozen_kinds(["hf:a", "hf:b"], t), t)
            with self.assertRaises(ValueError):          # a seed the table lacks
                S.frozen_kinds(["hf:a", "hf:b", "hf:z"], t)
            with self.assertRaises(ValueError):          # a non-seed that is not an extra: kind
                S.frozen_kinds(["hf:a"], t)
        finally:
            S.EXTRAS = old
        self.assertRegex(S.NOTE_COMMIT, r"^[0-9a-f]{40}$")

    def test_card_hours_and_missing_is_not_zero(self):
        import aim_scores as S
        from datetime import datetime, timedelta
        t0 = datetime(2026, 12, 1)
        log = {"a": [t0, t0 + timedelta(hours=3)], "b": [t0], "c": []}
        self.assertEqual(S.card_hours(["a", "b", "c"], log.get), {"a": 3.0, "b": 0.0, "c": None})
        kinds = [{"name": "k", "evaluable": True, "cohort": "p42_frozen"}]
        no_bar = S.score(kinds, 25.0, card_n=8)["k"]
        self.assertIsNone(no_bar["record"])                       # no bar: missing, not a measured 0
        self.assertEqual((no_bar["card_cost"], no_bar["card_cost_n"]), (25.0, 8))
        res = [{"kind": "k", "score": 0.9}, {"kind": "k", "score": 0.4}]
        self.assertEqual(S.score(kinds, 25.0, res, {"k": 0.5})["k"]["record"], 1)
        self.assertEqual(S.rule(S.score(kinds, 25.0))["why"], "1 of 1 kinds have no record (first: k)")

    def test_shallow_clone_gives_no_card_cost(self):
        import aim_scores as S
        real = S._git
        def fake(*a):
            if a[0] == "rev-parse":
                return "true\n"
            if a[0] == "show" and a[1].endswith(":store/seeds.json"):
                return json.dumps({"problems": [{"id": k} for k in self.seeds()]})
            if a[0] == "show":
                return "\n".join(f"| {k} | pass | x |" for k in self.seeds() + [f"extra:e{i}" for i in range(8)])
            raise AssertionError(a)
        import json
        S._git = fake
        try:
            out = S.run()
        finally:
            S._git = real
        self.assertTrue(all(v["card_cost"] is None and v["card_cost_n"] == 0 for v in out.values()))
        self.assertEqual(sum(v["cohort"] == "p42_frozen" for v in out.values()), len(self.seeds()) + 8)

    def test_card_snapshot_ignores_later_commits(self):
        # GPT's counterexample on #797 at a75158e: a card deleted after the rule was fixed moved c_card (48 -> 36 h,
        # n 3 -> 2) with the same recorded window. A pinned commit's tree and ancestry cannot move.
        import aim_scores as S, shutil, subprocess, tempfile
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        def g(*a, env=None):
            return subprocess.run(["git", *a], cwd=d, capture_output=True, text=True, check=True,
                                  env=dict(os.environ, **(env or {}))).stdout
        g("init", "-q"); g("config", "user.email", "t@t"); g("config", "user.name", "t"); g("config", "commit.gpgsign", "false")
        def commit(path, when, text="x", rm=False):
            full = os.path.join(d, path)
            if rm:
                g("rm", "-rq", path)
            else:
                os.makedirs(os.path.dirname(full), exist_ok=True); open(full, "a").write(text)
                g("add", path)
            g("commit", "-qm", path, env={"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when})
            return g("rev-parse", "HEAD").strip()
        for card, hours in (("a", 24), ("b", 48), ("c", 192)):
            commit(f"tasks/{card}/f", "2026-12-01T00:00:00+00:00", card)
            commit(f"tasks/{card}/f", f"2026-12-0{1 + hours // 24}T00:00:00+00:00" if hours < 192 else "2026-12-09T00:00:00+00:00", "2")
        snap = g("rev-parse", "HEAD").strip()
        git = lambda *a: g(*a)
        before = S.card_snapshot(snap, git)
        self.assertEqual(before, ({"a": 24.0, "b": 48.0, "c": 192.0}, 48.0, 3))
        commit("tasks/c", "2026-12-11T00:00:00+00:00", rm=True)                     # later delete
        commit("tasks/d/f", "2026-11-01T00:00:00+00:00")                             # later add, backdated
        commit("tasks/a/f", "2026-12-20T00:00:00+00:00", "more")                    # later edit
        g("mv", "tasks/b", "tasks/b2")                                               # later move
        g("commit", "-qm", "mv", env={"GIT_AUTHOR_DATE": "2026-11-01T00:00:00+00:00", "GIT_COMMITTER_DATE": "2026-11-01T00:00:00+00:00"})
        self.assertEqual(S.card_snapshot(snap, git), before)
        self.assertNotEqual(S.card_snapshot(g("rev-parse", "HEAD").strip(), git), before)   # HEAD would have moved it
        self.assertRegex(S.SNAPSHOT, r"^[0-9a-f]{40}$")

    def test_run_reads_the_pinned_snapshot_and_keeps_cohorts_apart(self):
        import aim_scores as S, json
        seen, real_git, real_snap = [], S._git, S.card_snapshot
        def fake(*a):
            if a[0] == "rev-parse":
                return "false\n"
            if a[0] == "show" and a[1].endswith(":store/seeds.json"):
                seen.append(a[1])
                return json.dumps({"problems": [{"id": k} for k in self.seeds()]})
            return "\n".join(f"| {k} | pass | x |" for k in self.seeds() + [f"extra:e{i}" for i in range(8)])
        S._git, S.card_snapshot = fake, lambda ref: (seen.append(ref) or ({"a": 1.0}, 1.0, 1))
        try:
            out = S.run()
        finally:
            S._git, S.card_snapshot = real_git, real_snap
        self.assertEqual(seen, [f"{S.SNAPSHOT}:store/seeds.json", S.SNAPSHOT])
        self.assertTrue(all(v["card_cost_ref"] == S.SNAPSHOT for v in out.values()))
        with self.assertRaises(ValueError):
            S.score([{"name": "k", "evaluable": True, "cohort": "p42_frozen"},
                     {"name": "k", "evaluable": False, "cohort": "exploratory"}], 1.0)

    @staticmethod
    def seeds():
        import json
        return [p["id"] for p in json.load(open(os.path.join(os.path.dirname(HERE), "store", "seeds.json")))["problems"]]


class ChecksDue(unittest.TestCase):
    """2026-12-22: six changes name in their PR how their effect is judged; one script applies it to the first cases since each landed."""
    T0 = "2026-12-23T00:00:00Z"

    def test_only_the_first_cases_since_the_change_count(self):
        import checks_due as C
        call = lambda k, st=200, lat=100, run="propose-1", day="24": {"t": f"2026-12-{day}T{k // 60:02}:{k % 60:02}:00Z", "status": st, "latency_s": lat, "run": run}
        calls = [call(0, 0, 340, day="22")] * 9 + [call(k, 0, 340) for k in range(3)] + [call(3, 0, 20), call(4, 503), call(5, 400), call(6, 0, 340, run="tier-1")] \
            + [call(k) for k in range(7, 203)] + [call(k, 0, 340) for k in range(203, 230)]
        r = C.stream(self.T0, calls[::-1])
        self.assertEqual(r, {"n": 200, "need": 200, "cut": 3, "unstreamed": "1/1"})     # not the day before, other statuses, other callers, short failures or later calls
        self.assertEqual(C.stream(self.T0, [call(1, 503), call(2, 400), call(3, 0, 340)])["n"], 1)   # an error the provider sent is neither
        # 2026-12-23: in the first 13 hours no streamed call was cut off, and none of the worker's 25 unstreamed ones: the provider had recovered
        others = [dict(call(k, st, 340, run="worker-1"), model=m) for k, st, m in ((3, 200, None), (4, 0, None), (5, 0, "another"), (6, 503, None), (250, 0, None))]
        self.assertEqual(C.stream(self.T0, [call(k) for k in range(1, 9)] + others)["unstreamed"], "1/2")   # the same model, answered or cut off, while ours were counted
        self.assertEqual(C.stream(self.T0, []), {"n": 0, "need": 200, "cut": 0, "unstreamed": "0/0"})
        self.assertEqual(C.one("stream", dict(r, since="x"))[0], "holds"); self.assertEqual(C.one("stream", dict(r, cut=4, since="x"))[0], "fails")   # under 2%
        res = [{"name": f"prop-{k}-0", "fixes": 1, "valid": k < 109} for k in range(99, 121)] + [{"name": "prop-1-0", "valid": True}]
        self.assertEqual(C.repair(self.T0, res[::-1]), {"n": 20, "need": 20, "valid": 10})   # 99 to 118, by number
        self.assertEqual([C.one("repair", {"n": 20, "need": 20, "valid": v, "since": "x"})[0] for v in (8, 7)], ["holds", "fails"])

    def test_the_first_eleven_experiments_are_fixed_by_when_they_started(self):
        """GPT's review of 2026-12-23: 8 lost runs were passed over and the next 11 verdicts read as 11 of 11."""
        import checks_due as C
        say = {"holds": ("verdict", "experiment x: holds: 3 (u)"), "late": ("late_result", "late, after the item left scheduled: experiment x: fails: 3 (u)"),
               "late_invalid": ("late_result", "late, after the item left scheduled: experiment x: invalid: 3 (u)")}
        ex = lambda k, *out, h=1, status="done", born="2026-12-24T00:00:00Z", **o: dict({"id": k, "status": status, "experiment": {"name": "x"}, "split_from": "P1", "origin": "generated",
            "generated_at": born, "runs": [{"at": f"2026-12-25T{h:02}:{n:02}:00Z", "outcome": say.get(x, (x, x))[0], "result": say.get(x, (x, x))[1]} for n, x in enumerate(out)]}, **o)
        count = lambda *items: C.dry_run(self.T0, {"items": list(items)[::-1]})
        verdicts = [ex(f"V{i:02}", "dispatch", "holds", h=9) for i in range(11)]
        lost = lambda st: [ex(f"L{i}", "dispatch", "lost", status=st) for i in range(8)]
        r = count(*lost("done"), *verdicts)
        self.assertEqual(r, {"n": 11, "need": 11, "verdict": 3, "invalid": 0, "lost": 8, "waiting": 0})
        self.assertEqual(C.one("dry_run", dict(r, since="x"))[0], "fails")
        r = count(*lost("open"), *verdicts)                       # they will be started again: nothing is decided, and nobody takes their place
        self.assertEqual((r["n"], r["waiting"], C.one("dry_run", dict(r, since="x"))[0]), (3, 8, "pending"))
        one = lambda *out, **o: next(k for k, v in count(ex("A", *out, **o)).items() if k not in ("n", "need") and v)
        self.assertEqual([one("dispatch", "lost", "dispatch", "holds"), one("dispatch", "invalid", "redo", "dispatch", "holds"), one("dispatch", "lost", "late"),
                          one("dispatch", "lost", "late_invalid"), one("dispatch", status="scheduled"), one("dispatch", "lost", "lost", status="escalated"), one("dispatch", "lost", status="parked")],
                         ["verdict", "invalid", "verdict", "invalid", "waiting", "waiting", "lost"])   # K274; the first word that comes back counts
        for other in (ex("C", "dispatch", "holds", born="2026-12-20T00:00:00Z"), ex("D", "dispatch", "holds", split_from=None), ex("E", "dispatch", "holds", origin="follow-up"),
                      ex("F", "decide_done"), dict(ex("G", "dispatch", "holds"), experiment=None)):   # cut before the change, not by the splitter, never started, no experiment
            self.assertEqual(count(other)["n"] + count(other)["waiting"], 0, other["id"])
        self.assertEqual([C.one("dry_run", dict(r, n=11, verdict=v, since="x"))[0] for v in (8, 7)], ["holds", "fails"])

    def test_defects_found_by_look_up_are_mended_or_not(self):
        import checks_due as C
        run = lambda k, looked, day="24": {"at": f"2026-12-{day}T00:{k:02}:00Z", **({"looked": looked} if looked else {})}
        q = {"items": [{"id": "A", "runs": [run(k, [2, 0] if k < 5 else [1, 1]) for k in range(9, -1, -1)] + [run(11, [1, 0]), run(3, None)]},
                       {"id": "B", "runs": [run(1, [1, 0], day="22")]}, {"id": "C"}]}
        r = C.lookup(self.T0, q)
        self.assertEqual(r, {"n": 10, "need": 10, "mended": 5, "unknown": 0})   # not the run before the change, not the eleventh, not those without a defect
        self.assertEqual([C.one("lookup", dict(r, since="x", **o))[0] for o in ({}, {"mended": 4}, {"n": 9})], ["holds", "fails", "pending"])
        # GPT's review of 2026-12-23: a last draft that could not be looked up is not one without defects
        q["items"][0]["runs"] += [run(k, [3, None]) for k in (0, 4)] + [run(30, [3, None])]
        self.assertEqual(C.lookup(self.T0, q), {"n": 10, "need": 10, "mended": 5, "unknown": 2})   # the one after the tenth is not counted
        self.assertEqual(C.lookup(self.T0, {"items": [{"runs": [run(1, [3, None]), run(2, [1, 0])]}]}), {"n": 1, "need": 10, "mended": 1, "unknown": 1})

    def test_retries_are_counted_up_to_the_hundredth(self):
        import types, unittest.mock
        import checks_due as C
        runs = lambda q, since: [r for i in q["items"] for r in i["runs"] if r["at"] >= since and r["k"]]
        fake = types.SimpleNamespace(retry_yield=lambda q, since, told=None: (len(runs(q, since)), sum(r["k"] == "pr" for r in runs(q, since)), sum(r["k"] == "same" for r in runs(q, since)))
                                     if told is None else (60, 20, 9))
        kinds = ["pr"] * 36 + ["same"] * 13 + ["other"] * 51 + ["pr"] * 40       # what comes after the hundredth must not count
        q = {"items": [{"id": "K", "runs": [{"at": f"2026-12-24T{n // 60:02}:{n % 60:02}:00Z", "k": k} for n, k in enumerate(kinds)]}, {"id": "L", "runs": [{"at": "2026-12-22T00:00:00Z", "k": "pr"}]}]}
        with unittest.mock.patch.dict(sys.modules, {"digest": fake}):
            r = C.reasons(self.T0, q)
            self.assertEqual(r, {"n": 100, "need": 100, "pr": 36, "same": 13, "told": [60, 20, 9]})   # told: beside it, never deciding
            self.assertEqual(C.reasons(self.T0, {"items": [dict(q["items"][0], runs=q["items"][0]["runs"][:7])]})["n"], 7)
            self.assertEqual(C.reasons(self.T0, {"items": []})["n"], 0)
        self.assertEqual([C.one("reasons", dict(r, since="x", **o))[0] for o in ({}, {"pr": 35}, {"pr": 35, "same": 12}, {"n": 99})], ["holds", "fails", "holds", "pending"])

    def test_the_verdict_names_every_check(self):
        import checks_due as C
        pend = {c: {"since": None} for c in C.LANDED}
        got = C.rule(pend)
        self.assertEqual((got["verdict"], got["why"][:26]), ("invalid", "pending: 0 of 6 settled. s"))
        # GPT's review of 2026-12-23: one check that held closed the item, and the other five were never looked at again
        ok = {"stream": {"n": 200, "need": 200, "cut": 1}, "reasons": {"n": 100, "need": 100, "pr": 40, "same": 5, "told": [60, 30, 4]}, "dry_run": {"n": 11, "need": 11, "verdict": 9},
              "repair": {"n": 20, "need": 20, "valid": 9}, "lookup": {"n": 10, "need": 10, "mended": 6, "unknown": 0}, "history": {"own": {"verdict": "holds", "why": "gain"}, "n": 800, "need": 800}}
        ok = {c: dict(v, since="x") for c, v in ok.items()}
        self.assertEqual(C.rule(ok)["verdict"], "holds")
        for c in C.LANDED:   # each of them alone keeps the item open, whatever the others say
            got = C.rule(dict(ok, **{c: {"since": None}}))
            self.assertEqual((got["verdict"], got["why"].startswith("pending: 5 of 6 settled. ")), ("invalid", True), c)
        bad = dict(ok, repair=dict(ok["repair"], valid=7))
        self.assertEqual(C.rule(bad)["verdict"], "fails")
        self.assertTrue(C.rule(bad)["why"].startswith("repair fails (20/20: valid 7); stream holds (200/200: cut 1)"), C.rule(bad)["why"])
        # review 2026-12-23: with its whole cohort assigned and too few of it scored, the comparison stays invalid for ever; read as a wait it kept five settled checks open
        void = dict(ok, history={"since": "x", "own": {"verdict": "invalid", "why": "only 500 scored"}, "n": 800, "need": 800})
        got = C.rule(void)
        self.assertEqual((got["verdict"], got["why"][:43]), ("invalid", "history undecidable (only 500 scored); stre"))   # no "pending: ": the drain closes it, with the reason
        self.assertEqual(C.rule(dict(void, repair=bad["repair"]))["verdict"], "fails")
        got = C.rule(dict(bad, history={"since": "x", "own": {"verdict": "invalid", "why": "12 of 800 " + "x" * 900}, "n": 12, "need": 800}))
        self.assertTrue(got["why"].startswith("pending: 5 of 6 settled. repair fails (20/20: valid 7)"), got["why"])   # what is settled is named at once, first what failed
        self.assertLess(len(got["why"]), 420); self.assertIn("history pending (12 of 800", got["why"])
        import run_one
        self.assertIn(got["verdict"], run_one.VERDICTS)

    def test_the_history_check_counts_who_was_assigned(self):
        import types, unittest.mock
        import checks_due as C
        run = lambda h, c: {"tasks": {"a": {"history": {"gains": [0] * h}, "control": {"gains": [0] * c}}, "b": {"history": {"gains": [0] * 5}}}}
        for r, n in ((run(795, 800), 800), (run(795, 799), 799), ({"error": "not readable"}, 0)):   # a run that failed is tried again
            with unittest.mock.patch.dict(sys.modules, {"proposer_history": types.SimpleNamespace(run=lambda: r, rule=lambda x: {"verdict": "invalid", "why": "w"}, NEED=800)}):
                got = C.history(self.T0, None)
            self.assertEqual(got, {"own": {"verdict": "invalid", "why": "w"}, "n": n, "need": 800})
            self.assertEqual(C.one("history", dict(got, since="x"))[0], "undecidable" if n == 800 else "pending")

    def test_it_finds_when_a_change_landed_and_what_was_repaired(self):
        import subprocess, unittest.mock
        import checks_due as C
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, GIT_COMMITTER_DATE="2026-12-24T08:00:00+10:00", GIT_AUTHOR_DATE="2026-12-20T08:00:00+10:00")
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, env=env)
            git("init", "-q")
            for f, text in (("worker/digest.py", "x = 1\n"), ("worker/digest.py", "def retry_yield(q, since):\n    pass\n"), ("proposals/prop-1-0/result.json", '{"name": "prop-1-0", "fixes": 2}'),
                            ("proposals/prop-1-0/fixes.json", "[]"), ("proposals/prop-1-1/result.json", '{"name": "prop-1-1"}')):
                os.makedirs(os.path.join(d, os.path.dirname(f)), exist_ok=True)
                with open(os.path.join(d, f), "w") as fh:
                    fh.write(text)
                git("add", "-A"); git("commit", "-qm", "x")
            git("update-ref", "refs/remotes/origin/proposals", "HEAD")
            env["GIT_COMMITTER_DATE"] = "2026-12-28T08:00:00+10:00"   # a later commit that touches the same text is not the landing
            with open(os.path.join(d, "worker/digest.py"), "a") as fh:
                fh.write("def retry_yield(q, since):\n    return 1\n")
            git("add", "-A"); git("commit", "-qm", "x")
            with unittest.mock.patch.object(C, "ROOT", d), unittest.mock.patch.dict(os.environ, {"TZ": "Australia/Brisbane"}):
                self.assertEqual((C.landed("reasons"), C.landed("stream")), ("2026-12-23T22:00:00Z", None))   # the commit's own time, in UTC
                self.assertEqual(C.proposals(), [{"name": "prop-1-0", "fixes": 2}])


class TestWorkflowCodeRefs(unittest.TestCase):
    def test_rule_verdicts(self):
        import workflow_code_refs as W
        one = {"workflows": {"a.yml": {"refs": ["x.py"], "triggers": ["push"]},
                             "b.yml": {"refs": [], "triggers": []}}, "count": 2}
        self.assertEqual(W.rule(one)["verdict"], "holds")
        self.assertEqual(W.rule({"workflows": {}, "count": 0})["verdict"], "invalid")


class TestP20eLanes(unittest.TestCase):
    def test_rule(self):
        import p20e_lanes_test as P
        day = lambda fin, acc: {"finished": fin, "valid": 0, "accepted": acc, "reviewed": 50,
                                "p5_valid": 12, "p5_total": 15}
        res = lambda b, t: {"baseline": {f"b{i}": x for i, x in enumerate(b)},
                            "treatment": {f"t{i}": x for i, x in enumerate(t)}}
        self.assertEqual(P.rule({})["verdict"], "invalid")
        self.assertEqual(P.rule({"error": "x"})["verdict"], "invalid")
        base = [day(5, 40)] * 2
        self.assertEqual(P.rule(res(base, [day(10, 40)] * 2))["verdict"], "holds")
        self.assertEqual(P.rule(res(base, [day(10, 10)] * 2))["verdict"], "fails")


class TestFulltextReach(unittest.TestCase):
    def test_rule_verdicts(self):
        import fulltext_reach as FR
        def fake(hits):
            return {"papers": [{"id": i, "http_status": 200, "results_chars": 900 if k < hits else 0}
                               for k, i in enumerate(FR.IDS)]}
        called = []
        real = FR.run
        FR.run = lambda: called.append(1)
        try:
            six = FR.rule(fake(6))
            five = FR.rule(fake(5))
        finally:
            FR.run = real
        self.assertEqual(six["verdict"], "holds")
        self.assertEqual(five["verdict"], "fails")
        self.assertEqual(called, [])
        dead = {"papers": [{"id": i, "http_status": None, "results_chars": 0} for i in FR.IDS]}
        self.assertEqual(FR.rule(dead)["verdict"], "invalid")


class TestTierRecheckRule(unittest.TestCase):
    def test_contract(self):
        import run_one as R
        m, _ = R.load("tier_recheck_rule")
        self.assertTrue(isinstance(m.PLAN, str) and len(m.PLAN) > 40)
        r = m.run()
        self.assertIsInstance(r, dict)
        self.assertIn(m.rule(r)["verdict"], ("holds", "fails", "invalid"))

    def test_rule_invalid_lt40(self):
        import tier_recheck_rule as T
        got = T.rule({"labelled": 39, "rows": [{}]*39})
        self.assertEqual(got["verdict"], "invalid")
        self.assertTrue(got["why"].startswith("pending: "))   # it waits for labels, it has not failed

    def test_rule_invalid_bad_row(self):
        import tier_recheck_rule as T
        rows = [{"id": "1", "should_land": True, "today_once": True, "two_of_three": True, "facts_once": True}] * 40
        rows[0]["should_land"] = "x"
        self.assertEqual(T.rule({"labelled": 40, "rows": rows})["verdict"], "invalid")


class TestJailAttackCalibration(unittest.TestCase):
    def test_stub_plan_run_rule(self):
        import run_one as R
        m, _ = R.load("jail_attack_calibration")
        self.assertTrue(isinstance(m.PLAN, str) and m.PLAN.strip())
        r = m.run()
        self.assertIsInstance(r, dict)
        self.assertIn(m.rule(r)["verdict"], ("holds", "fails", "invalid"))


class TestPerfXcheck(unittest.TestCase):
    def test_parse_and_contract(self):
        import perf_xcheck as X
        self.assertIsInstance(X.PLAN, str)
        self.assertTrue(X.PLAN.strip())
        self.assertEqual(X.parse_perf_stderr("1234567,,instructions:u,1000,100.00,,"), 1234567)
        self.assertIsNone(X.parse_perf_stderr("<not supported>,,instructions:u,0,0.00,,"))
        self.assertIsNone(X.parse_perf_stderr("<not counted>,,instructions:u,0,0.00,,"))
        self.assertIsInstance(X.run(), dict)
        self.assertIn(X.rule(X.run())["verdict"], ("holds", "fails", "invalid"))

    def test_run_without_perf(self):
        import unittest.mock
        import perf_xcheck as X
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.dict(os.environ, {"PATH": d}):
            r = X.run()
        self.assertIsNone(r["perf_ir"])
        self.assertIsInstance(r["perf_why"], str)
        self.assertTrue(r["perf_why"].strip())
        self.assertLessEqual({"perf_ir", "perf_why", "cachegrind_ir", "cachegrind_why"}, set(r))
        self.assertIn("qemu_ir", r)
        self.assertIsInstance(r["qemu_why"], str)

    def test_qemu_parse_and_missing(self):
        import unittest.mock
        import perf_xcheck as X
        self.assertEqual(X.parse_qemu_output("total insns: 4242\n"), 4242)
        self.assertIsNone(X.parse_qemu_output("no count here\n"))
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.dict(os.environ, {"PATH": d}):
            n, why = X.qemu_count(X.FIXED)
        self.assertIsNone(n)
        self.assertTrue(why.strip())

    def test_rule_verdicts(self):
        import perf_xcheck as X
        self.assertEqual(X.META["experiment"], "perf_xcheck")
        base = {"perf_ir": 1000, "perf_why": "", "qemu_ir": 1000, "qemu_why": "", "cachegrind_ir": 1030, "cachegrind_why": None}
        cases = [
            (base, "holds"),
            (dict(base, cachegrind_ir=1100), "fails"),
            (dict(base, cachegrind_ir=1200), "fails"),
            (dict(base, perf_ir=None, perf_why="no PMU", qemu_ir=None, qemu_why="no plugin"), "invalid"),
            (dict(base, cachegrind_ir=None, cachegrind_why="no count"), "invalid"),
        ]
        for res, verdict in cases:
            got = X.rule(res)
            self.assertEqual(got["verdict"], verdict, res)
            self.assertTrue(got["why"].strip(), res)


class TestPerfXcheckChoice(unittest.TestCase):
    def test_rule_chooses_among_independent_counts(self):
        import perf_xcheck as X
        base = {"perf_ir": 1000, "perf_why": "", "qemu_ir": 1000, "qemu_why": "", "cachegrind_ir": 1030, "cachegrind_why": None}
        only_perf = X.rule(dict(base, qemu_ir=1500))
        self.assertEqual(only_perf["verdict"], "holds")
        self.assertIn("chosen: perf", only_perf["why"])
        only_qemu = X.rule(dict(base, perf_ir=1500))
        self.assertEqual(only_qemu["verdict"], "holds")
        self.assertIn("chosen: qemu", only_qemu["why"])
        both = X.rule(base)
        self.assertEqual(both["verdict"], "holds")
        self.assertIn("chosen: perf", both["why"])
        neither = X.rule(dict(base, perf_ir=1500, qemu_ir=2000))
        self.assertEqual(neither["verdict"], "fails")
        self.assertIn("perf 1500", neither["why"])
        self.assertIn("qemu 2000", neither["why"])
        none = X.rule(dict(base, perf_ir=None, qemu_ir=None))
        self.assertEqual(none["verdict"], "invalid")


class TestJailAttackCurrent(unittest.TestCase):
    def test_stub_plan_run_rule(self):
        import run_one as R
        m, _ = R.load("jail_attack_current")
        self.assertTrue(isinstance(m.PLAN, str) and m.PLAN.strip())
        r = m.run()
        self.assertIsInstance(r, dict)
        self.assertEqual(r["status"], "not_run")
        self.assertNotIn("experiment", r)
        self.assertEqual(m.rule(r)["verdict"], "invalid")


class ProposerHistorySize(unittest.TestCase):
    def test_the_size_of_2026_12_25(self):
        """GPT review #237: sized from per-proposal coverage measured since the second model (PLAN.md), before the first toss."""
        import proposer_history as P
        self.assertEqual((P.NEED, P.SCORED, P.PER_TASK, P.SUPPORT), (1600, 640, 30, 0.9))
        self.assertIn("first 1,600 proposals", P.PLAN)
        self.assertIn("under 640 scored", P.PLAN)
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "runner", "proposals"))
        import propose
        self.assertEqual(P.POLICY, propose.POLICY)   # the rule the slots were assigned under is the one that counts them
        A = {"assignment": {"policy": P.POLICY}}
        ok = [dict(A, name=f"prop-{k}-0", arm=a, task="adult", extract="not scored") for a in ("history", "control") for k in range(1600)]
        self.assertIn("0 history and 0 control proposals scored of 1600 each", P.rule(P.run(ok))["why"])
        other = [dict(r, assignment={"policy": "x"}) for r in ok]
        self.assertIn("0 history and 0 control proposals assigned", P.rule(P.run(other))["why"])
        import subprocess, unittest.mock
        with tempfile.TemporaryDirectory() as d:   # read from the branch: only this trial's batches
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
            git("init", "-q", "-b", "proposals"); os.makedirs(os.path.join(d, "proposals"))
            with open(os.path.join(d, "proposals", "lost.jsonl"), "w") as f:
                f.write(json.dumps({"run": "1", "n": 3, "policy": P.POLICY}) + "\n" + json.dumps({"run": "2", "n": 3, "policy": "old"}) + "\n")
            git("add", "-A"); git("commit", "-qm", "x")
            with unittest.mock.patch.object(P, "ROOT", d), unittest.mock.patch.object(P, "records", lambda ref, plain=None: []), \
                    unittest.mock.patch.object(P, "reservations", lambda ref: {}):
                self.assertEqual(P.run(ref="proposals")["lost_batches"], [3, 1, ["1"]])
            with unittest.mock.patch.object(P, "ROOT", d), unittest.mock.patch.object(P, "records", lambda ref, plain=None: []):
                self.assertIn("ledger not readable", P.rule(P.run(ref="proposals", ledger="no-such-branch"))["why"])   # no denominator: invalid
            with open(os.path.join(d, "proposals", "lost.jsonl"), "a") as f:
                f.write("{not json\n")
            git("add", "-A"); git("commit", "-qm", "y")
            with unittest.mock.patch.object(P, "ROOT", d), unittest.mock.patch.object(P, "records", lambda ref, plain=None: []), \
                    unittest.mock.patch.object(P, "reservations", lambda ref: {}):
                self.assertIn("lost.jsonl unreadable", P.rule(P.run(ref="proposals"))["why"])   # unreadable is not zero
        self.assertIn("3200 slots recorded, 6 unknown",
                      P.rule(P.run([dict(r, extract="extracted", valid=True, mean=0.9, over_floor=0.1) for r in ok], lost_in=[6, 2]))["why"])

    def test_batches_are_the_units_when_their_proposals_move_together(self):
        """Proposals of one batch share an outage and a model (gain correlation 0.19 within a batch, 2026-12-25). Where whole
        batches fall to one arm and their slots move together, counting proposals as independent overstates the evidence."""
        import unittest.mock
        import proposer_history as P
        def rs(hit_batches):   # batches of 4, all of one arm; a batch's slots share their outcome
            out = []
            for a, hits in (("history", hit_batches), ("control", 200)):
                for b in range(400):
                    for k in range(4):
                        ok = b < hits
                        out.append({"assignment": {"policy": P.POLICY}, "name": f"prop-{a[0]}{b}-{k}", "arm": a, "task": "adult", "extracted": True, "extract": "extracted",
                                    "valid": ok, **({"mean": P.BEST["adult"], "over_floor": 0.1} if ok else {})})
            return out
        v = P.rule(P.run(rs(220)))   # +0.05: 2.8 independent SEs, 1.4 batch SEs
        self.assertEqual(v["verdict"], "fails")
        self.assertIn("independent 0.018, by batch 0.035 (800 batches)", v["why"])
        self.assertEqual(P.rule(P.run(rs(240)))["verdict"], "holds")   # +0.10: 2.8 batch SEs
        # arms mixed in each batch, a shared batch effect: the batch SE is the smaller, so the independent one decides
        mixed = [{"assignment": {"policy": P.POLICY}, "name": f"prop-{b}-{k}", "arm": ("history", "control")[k % 2], "task": "adult", "extracted": True, "extract": "extracted",
                  "valid": b % 2 == 0 or (k % 2 == 0 and b % 10 == 1), **({"mean": P.BEST["adult"], "over_floor": 0.1})} for b in range(800) for k in range(4)]
        v = P.rule(P.run(mixed))
        self.assertIn("gain per assigned proposal +0.100 (SE 0.018)", v["why"])

    def test_reserved_slots_without_a_record_are_unknown(self):
        """GPT reviews #248 and #255: the ledger's reservations are the denominator, and one reserved slot without a record of this
        policy makes the trial invalid (its arm, task and outcome are unknown, so no bound is assumed)."""
        import proposer_history as P
        A = {"assignment": {"policy": P.POLICY}}
        def rs(hist_hits):   # 3 slots a batch, both arms in each batch; control valid in half, history in hist_hits of 100
            out = []
            for i in range(3200):
                a = ("history", "control")[i % 2]
                ok = (i // 2) % 100 < (hist_hits if a == "history" else 50)
                out.append(dict(assignment={"policy": P.POLICY, "arm": a}, name=f"prop-{1000 + 2 * (i // 3)}-{i % 3}", arm=a, task="adult", extracted=True, extract="extracted", valid=ok,
                                **({"mean": P.BEST["adult"], "over_floor": 0.1} if ok else {})))
            return out
        full = {str(1000 + 2 * b): 3 for b in range(1066)}; full["3132"] = 2   # what the ledger reserved (the last batch holds 2)
        self.assertEqual(P.rule(P.run(rs(90), reserved_in=full))["verdict"], "holds")
        v = P.rule(P.run(rs(90), lost_in=(6400, 2134)))   # GPT #248: 3,200 recorded, 6,400 known to be lost
        self.assertEqual(v["verdict"], "invalid")
        self.assertIn("slots without a record: 3200 slots recorded, 6400 unknown", v["why"])
        gone = dict(full); gone.update({str(9000 + b): 3 for b in range(30)})   # 30 batches reserved after the cohort's last: outside
        self.assertEqual(P.rule(P.run(rs(90), reserved_in=gone))["verdict"], "holds")
        one = dict(full); one["1000"] = 4   # a single reserved slot with no record
        self.assertIn("3200 slots recorded, 1 unknown of 3201 reserved", P.rule(P.run(rs(90), reserved_in=one))["why"])
        # a ledger with no reservation for batches of this trial (rebuilt, compacted, reworded) cannot bound the unknown: invalid
        for res in ({}, {k: v for k, v in full.items() if int(k) % 4}, {k: 2 for k in full}):
            v = P.rule(P.run(rs(90), reserved_in=res))
            self.assertEqual(v["verdict"], "invalid", v["why"])
            self.assertIn("the ledger and the proposals branch disagree", v["why"])
        # a batch is set aside as another rule's only with a folder for every reserved slot and no assignment in any of them
        between = {str(1001 + 2 * b): 3 for b in range(40)}
        self.assertIn("120 unknown", P.rule(P.run(rs(90), reserved_in={**full, **between}))["why"])   # no folders: unknown
        self.assertEqual(P.rule(P.run(rs(90), reserved_in={**full, **between}, other_in={k: {0, 1, 2} for k in between}))["verdict"], "holds")
        self.assertIn("120 unknown", P.rule(P.run(rs(90), reserved_in={**full, **between}, other_in={k: {0, 1} for k in between}))["why"])   # a result short: not set aside
        self.assertIn("120 unknown", P.rule(P.run(rs(90), reserved_in={**full, **between}, other_in={k: {0, 1, 5} for k in between}))["why"])   # slot 2 not among them
        mine = [dict(name=f"prop-{k}-0", assignment={"policy": None, "unreadable": True}) for k in between]   # this trial's code wrote them
        self.assertIn("120 unknown", P.rule(P.run(rs(90) + mine, reserved_in={**full, **between}, other_in={k: {0, 1, 2} for k in between}))["why"])

    def test_gpts_counterexamples_of_2026_12_25(self):
        """GPT review #255, both exactly as given: an unknown slot is not bounded by assumption, and a batch is not set aside
        as another rule's without proof for each of its slots."""
        import proposer_history as P
        def one(a, ok, k):
            return {"name": f"prop-{k}-0", "arm": a, "task": "adult", "extracted": True, "extract": "extracted", "valid": ok,
                    "assignment": {"policy": P.POLICY, "arm": a}, **({"mean": P.BEST["adult"], "over_floor": P.BEST["adult"] - 0.5} if ok else {})}
        rs = [one("history", k < 64, k) for k in range(1600)] + [one("control", k < 1, 10000 + k) for k in range(1600)]
        v = P.rule(P.run(rs, lost_in=(64, 22)))   # it said holds +0.039 with a "worst case" of +0.019; all 64 in control gives +0.001
        self.assertEqual(v["verdict"], "invalid", v["why"])
        self.assertEqual(P.rule(P.run(rs))["verdict"], "holds")
        recs = [{"name": "prop-20-0", "arm": "history", "assignment": {"policy": P.POLICY, "arm": "history"}},
                {"name": "prop-22-0", "arm": "control", "assignment": {"policy": P.POLICY, "arm": "control"}}]
        out = {"adult": {"history": {"gains": [0.0], "runs": ["20"]}, "control": {"gains": [0.0], "runs": ["22"]}}}
        cv = P.coverage(recs, out, {"20": 1, "21": 99, "22": 1}, [0, 0], {"20": {0}, "21": {0}, "22": {0}})
        self.assertEqual((cv["recorded"], cv["unknown"], cv["reserved"]), (2, 99, 101))   # it said 2, 0, 2: 21 was set aside unseen

    def test_gpts_counterexamples_of_2026_12_26(self):
        """GPT review #268: folders are no proof of a batch outside the trial, and a record that does not agree with its own
        assignment, or with the manifest kept for its batch, proves nothing."""
        import unittest.mock
        import proposer_history as P
        def one(a, k, run, **kw):
            ok = a == "history"
            return dict({"name": f"prop-{run}-{k}", "arm": a, "task": "adult", "extracted": True, "extract": "extracted", "valid": ok,
                         "assignment": {"policy": P.POLICY, "arm": a}, **({"mean": P.BEST["adult"], "over_floor": 0.1} if ok else {})}, **kw)
        rs = [one("history", k, 20) for k in range(30)] + [one("control", k, 22) for k in range(30)]
        res = {"20": 30, "21": 3, "22": 30}
        with unittest.mock.patch.object(P, "NEED", 30), unittest.mock.patch.object(P, "SCORED", 30), unittest.mock.patch.object(P, "PER_TASK", 1):
            v = P.rule(P.run(rs, reserved_in=res, other_in={}))   # run 21: folders, no readable result (it said holds, 60/0/60)
            self.assertIn("60 slots recorded, 3 unknown of 63 reserved", v["why"])
            self.assertEqual(P.rule(P.run(rs, reserved_in=res, other_in={"21": {0, 1, 2}}))["verdict"], "holds")   # results of no trial
            odd = {"name": "prop-21-0", "task": "adult", "assignment": {"policy": P.POLICY, "arm": "history"}}   # no arm of its own
            self.assertIn("60 slots recorded, 3 unknown", P.rule(P.run(rs + [odd], reserved_in=res, other_in={}))["why"])   # it said 61/0
            # the manifest kept for a batch decides its slots: a record for another task, arm or slot than it fixed is unknown
            man = {"20": {k: ("adult", "history") for k in range(30)}, "22": {k: ("adult", "control") for k in range(30)}}
            self.assertEqual(P.rule(P.run(rs, reserved_in={"20": 30, "22": 30}, manifests_in=man))["verdict"], "holds")
            man["20"][7] = ("text", "history")
            self.assertIn("59 slots recorded, 1 unknown", P.rule(P.run(rs, reserved_in={"20": 30, "22": 30}, manifests_in=man))["why"])
            man["20"][7] = ("adult", "control")
            self.assertIn("59 slots recorded, 1 unknown", P.rule(P.run(rs, reserved_in={"20": 30, "22": 30}, manifests_in=man))["why"])
            # a slot the ledger never reserved
            self.assertIn("disagree", P.rule(P.run(rs + [one("history", 30, 20)], reserved_in={"20": 30, "22": 30}))["why"])
            # one record a slot, named for its own folder, under a numbered batch (separate agent's check of b0a9d0590)
            for extra in (one("history", 3, 20), one("history", 0, "abc"), one("history", 0, "12-3"), one("history", 5, "020"), one("history", 0, "\u00b2"), one("history", 5, 20, _path="proposals/prop-20-6/result.json")):
                v = P.rule(P.run(rs + [extra], reserved_in=res, other_in={"21": {0, 1, 2}}))
                self.assertEqual(v["verdict"], "invalid", (extra["name"], v["why"]))
                self.assertIn("disagree", v["why"])
            self.assertEqual(P.rule(P.run([dict(r, _path=f"proposals/{r['name']}/result.json") for r in rs], reserved_in=res,
                                          other_in={"21": {0, 1, 2}}))["verdict"], "holds")

    def test_gpts_counterexample_of_2026_12_26_a_kept_manifest(self):
        """GPT review #279: a batch whose manifest was kept was assigned, so readable results that lack an assignment do not
        set it aside as another rule's."""
        import unittest.mock
        import proposer_history as P
        def one(a, k, run):
            ok = a == "history"
            return {"name": f"prop-{run}-{k}", "arm": a, "task": "adult", "extracted": True, "extract": "extracted", "valid": ok,
                    "assignment": {"policy": P.POLICY, "arm": a}, **({"mean": P.BEST["adult"], "over_floor": 0.1} if ok else {})}
        rs = [one("history", k, 20) for k in range(30)] + [one("control", k, 22) for k in range(30)]
        res = {"20": 30, "21": 3, "22": 30}
        old = {"21": {0, 1, 2}}   # prop-21-{0..2}: readable, no assignment, no arm
        with unittest.mock.patch.object(P, "NEED", 30), unittest.mock.patch.object(P, "SCORED", 30), unittest.mock.patch.object(P, "PER_TASK", 1):
            self.assertEqual(P.rule(P.run(rs, reserved_in=res, other_in=old, manifests_in={}))["verdict"], "holds")
            man = {"21": {k: ("adult", "history") for k in range(3)}}
            v = P.rule(P.run(rs, reserved_in=res, other_in=old, manifests_in=man))   # it said holds, 60/0/60
            self.assertEqual(v["verdict"], "invalid")
            self.assertIn("60 slots recorded, 3 unknown of 63 reserved", v["why"])

    def test_a_lost_batch_line_proves_its_batch_was_assigned(self):
        """Separate agent on 378241327: a lost.jsonl line under this policy, like a kept manifest, keeps its batch in the
        denominator even if readable results with no assignment sit in its folders; a line whose run is no batch number is
        unreadable."""
        import unittest.mock
        import proposer_history as P
        def one(a, k, run):
            ok = a == "history"
            return {"name": f"prop-{run}-{k}", "arm": a, "task": "adult", "extracted": True, "extract": "extracted", "valid": ok,
                    "assignment": {"policy": P.POLICY, "arm": a}, **({"mean": P.BEST["adult"], "over_floor": 0.1} if ok else {})}
        rs = [one("history", k, 20) for k in range(30)] + [one("control", k, 22) for k in range(30)]
        res = {"20": 30, "21": 3, "22": 30}
        old = {"21": {0, 1, 2}}
        with unittest.mock.patch.object(P, "NEED", 30), unittest.mock.patch.object(P, "SCORED", 30), unittest.mock.patch.object(P, "PER_TASK", 1):
            cv = P.run(rs, reserved_in=res, other_in=old, lost_in=(3, 1, ["21"]))["coverage"]
            self.assertEqual((cv["recorded"], cv["unknown"], cv["reserved"]), (60, 3, 63))   # it said 60/3/60: the sum did not add up
            self.assertEqual(P.rule(P.run(rs, reserved_in=res, other_in=old, lost_in=(3, 1, ["21"])))["verdict"], "invalid")
        import json, os, subprocess, tempfile
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
            git("init", "-q", "-b", "proposals"); os.makedirs(os.path.join(d, "proposals"))
            with open(os.path.join(d, "proposals", "lost.jsonl"), "w") as f:
                f.write(json.dumps({"run": "021", "n": 3, "policy": P.POLICY}) + "\n")
            git("add", "-A"); git("commit", "-qm", "x")
            with unittest.mock.patch.object(P, "ROOT", d):
                self.assertRaises(RuntimeError, P.lost, "proposals")

    def test_what_each_arm_spent_is_said(self):
        import proposer_history as P
        def one(a, k, ok, calls):
            return {"assignment": {"policy": P.POLICY}, "name": f"prop-{k}-0", "arm": a, "task": "adult", "extracted": True, "extract": "extracted", "valid": ok,
                    "model": "g", "n_attempts": len(calls), "repair_cost": {"cpu_s": 2},
                    "attempts": [{"model": m, "status": s, "latency_s": 10} for m, s in calls],
                    **({"mean": P.BEST["adult"], "over_floor": 0.1} if ok else {})}
        rs = ([one("history", k, k % 2 == 0, [("n", 503), ("g", 200)]) for k in range(1600)]
              + [one("control", k, k % 2 == 0, [("g", 200)]) for k in range(1600)])
        v = P.rule(P.run(rs))
        self.assertIn("gain per model call 0.250 against 0.500; calls 3200 against 1600, model seconds 32000 against 16000", v["why"])
        self.assertIn("repair CPU seconds 3200 against 3200; lost before asked 0 against 0; answered by g 1600 against g 1600; tried last g 1600 against g 1600", v["why"])


class ProposerHistory(unittest.TestCase):
    def setUp(self):   # the mechanism, at the size it was first registered with (the size itself: ProposerHistorySize)
        import unittest.mock
        import proposer_history as P
        for name, v in (("NEED", 800), ("SCORED", 600), ("POLICY", None)):   # fixtures written before slots carried a policy
            p = unittest.mock.patch.object(P, name, v)
            p.start()
            self.addCleanup(p.stop)

    def test_the_comparison_is_the_registered_one(self):
        import proposer_history as P
        self.assertEqual(P.gain({"valid": False, "mean": 0.9}), 0.0)
        self.assertAlmostEqual(P.gain({"valid": True, "task": "adult", "mean": 0.8680, "over_floor": 0.1}), 1.0)
        # fixed before the first toss (runner/proposals/PLAN.md, 2026-12-22): a change here is another test
        self.assertEqual((P.NEED, P.BEST), (800, {"adult": 0.8680, "text": 0.4998, "optdigits": 0.9906, "anomaly": 0.9770}))
        def one(arm, ok, t, k=0):
            return {"name": f"prop-{k}-0", "arm": arm, "task": t, "extracted": True, "extract": "extracted", "valid": ok, **({"mean": P.BEST[t] - 0.05, "over_floor": 0.05} if ok else {})}
        def rs(good, n=800, first=0):   # the control arm gains 0.5 in half of its proposals, the history arm in `good` of 10
            return [one(a, k % 10 < (good if a == "history" else 5), "adult" if k % 20 < 10 else "text", first + k) for a in ("history", "control") for k in range(n)]
        self.assertEqual(P.rule(P.run(rs(7)))["verdict"], "holds")
        self.assertEqual(P.rule(P.run(rs(5)))["verdict"], "fails")
        self.assertEqual(P.rule(P.run(rs(3)))["verdict"], "fails")
        self.assertEqual(P.rule(P.run(rs(9, 799)))["verdict"], "invalid")
        self.assertEqual(P.rule(P.run([r for r in rs(9, 2000) if r["arm"] == "history"] + [r for r in rs(9, 799) if r["arm"] == "control"]))["verdict"], "invalid")   # both arms
        # a later look sees the same proposals: the first 800 of each arm by run number, whatever came after
        first = P.rule(P.run(rs(5)))
        self.assertEqual(P.rule(P.run(rs(10, 3000, first=800) + rs(5))), first)
        self.assertEqual(P.rule(P.run([dict(r, name="prop-1000-0") for r in rs(10)] + [dict(r, name=f"prop-{999 - i % 800}-0") for i, r in enumerate(rs(5))])), first)   # by number, not as text
        # 2 standard errors of 0.025: 38 more hits of 800 (each a gain of 1) are 0.0475
        def flat(extra):
            return [dict(one(a, k < 400 + (extra if a == "history" else 0), "adult", k), over_floor=0.1, mean=P.BEST["adult"]) for a in ("history", "control") for k in range(800)]
        self.assertEqual([P.rule(P.run(flat(x)))["verdict"] for x in (26, 38, 42)], ["fails", "fails", "holds"])
        self.assertIn("gain per assigned proposal +0.075 (SE 0.025)", P.rule(P.run(flat(60)))["why"])
        # tasks count by their share: a gain on 40 proposals of one task does not outweigh a loss on 760 of the other
        def two(small, big):
            return [one(a, k % 10 < (5 if a == "control" else small if k < 40 else big), "text" if k < 40 else "adult", k) for a in ("history", "control") for k in range(800)]
        self.assertEqual(P.rule(P.run(two(10, 4)))["verdict"], "fails")
        self.assertIn("gain per assigned proposal -0.0", P.rule(P.run(two(10, 4)))["why"])
        self.assertEqual(P.rule(P.run([dict(r, extract="not scored") for r in rs(9)]))["verdict"], "invalid")   # no reply: assigned, not scored
        self.assertIn("valid 0.70 against 0.50", P.rule(P.run(rs(7)))["why"])

    def test_the_amendments_of_2026_12_23(self):
        """GPT's review of #699 (PR comment 02:03Z and Forge Mail 215), each fixture as GPT gave it, before the first toss."""
        import proposer_history as P
        self.assertEqual((P.SCORED, P.PER_TASK, P.SUPPORT), (600, 30, 0.9))
        def one(arm, ok, t, k, **kw):
            return dict({"name": f"prop-{k}-0", "arm": arm, "task": t, "extracted": True, "extract": "extracted", "valid": ok,
                         **({"mean": P.BEST[t] - 0.05, "over_floor": 0.05} if ok else {})}, **kw)
        # no task in both arms: said, not a ZeroDivisionError
        disjoint = [one("history", False, "adult", k) for k in range(800)] + [one("control", False, "text", k) for k in range(800)]
        v = P.rule(P.run(disjoint))
        self.assertEqual(v["verdict"], "invalid")
        self.assertIn("too little common support", v["why"])
        # one overlapping task with 2 per arm is not a comparison of 1,600 (it said holds +1.000, SE 0.000)
        thin = ([one("history", False, "adult", k) for k in range(798)] + [one("history", True, "text", 900 + k) for k in range(2)]
                + [one("control", False, "optdigits", k) for k in range(798)] + [one("control", False, "text", 900 + k) for k in range(2)])
        self.assertEqual(P.rule(P.run(thin))["verdict"], "invalid")
        # the same gain in every record: no math domain error from rounding
        const = [dict(one(a, True, "adult", k), over_floor=0.123, mean=P.BEST["adult"] - 0.2) for a in ("history", "control") for k in range(800)]
        v = P.rule(P.run(const))
        self.assertEqual(v["verdict"], "fails")
        self.assertIn("+0.000 (SE 0.000)", v["why"])
        # unanswered proposals count against their arm: history gains 0.5 on the 650 it scored, control the same 0.5 on all
        # 800 when half of them gain. Among scored ones history looks better; per assigned proposal it is not
        miss = ([one("history", k < 650, "adult", k, **({} if k < 650 else {"extract": "not scored", "extracted": False})) for k in range(800)]
                + [one("control", k % 10 < 5, "adult", k) for k in range(800)])
        v = P.rule(P.run(miss))
        self.assertEqual(v["verdict"], "holds")   # 650 of 800 against 400 of 800: a real gain per call
        miss = ([one("history", k < 400, "adult", k, **({} if k < 650 else {"extract": "not scored", "extracted": False})) for k in range(800)]
                + [one("control", k % 10 < 5, "adult", k) for k in range(800)])
        v = P.rule(P.run(miss))
        self.assertEqual(v["verdict"], "fails")   # equal per call, though 400 of 650 scored looks better than 400 of 800
        self.assertIn("scored 650 and 800", v["why"])
        self.assertIn("gain among scored only +0.", v["why"])
        # a cohort mostly lost to an outage decides nothing
        lost = [one(a, True, "adult", k, **({} if k < 599 else {"extract": "not scored", "extracted": False})) for a in ("history", "control") for k in range(800)]
        self.assertIn("needs 600", P.rule(P.run(lost))["why"])
        # repaired outcomes (known_fix.py, #700) are counted per arm, beside the verdict
        rep = [one(a, True, "adult", k, **({"fixes": 1, "after_repair": True} if a == "history" and k < 7 else {})) for a in ("history", "control") for k in range(800)]
        self.assertIn("repaired by rule 7 against 0", P.rule(P.run(rep))["why"])

    def test_gpts_counterexamples_of_2026_12_23(self):
        """The two counterexamples GPT reproduced on e3568a3c (owner's relay, 2026-12-23 19:00Z), as known-answer tests."""
        import proposer_history as P
        def one(arm, ok, k, lost=False):
            if lost:
                return {"name": f"prop-{k}-0", "arm": arm, "task": "adult", "extracted": False, "extract": "not scored", "valid": False}
            return {"name": f"prop-{k}-0", "arm": arm, "task": "adult", "extracted": True, "extract": "extracted", "valid": ok,
                    **({"mean": P.BEST["adult"] - 0.05, "over_floor": 0.05} if ok else {})}
        # 1. History improves answered proposals (57% valid against 50%) but nearly doubles unanswered calls (190 against
        # 100 of 800). Per attempted call it is no better (348 against 350 valid), so it must not hold. Both measures shown.
        rs = ([one("history", k % 100 < 57, k, lost=k % 800 >= 610) for k in range(1200)]
              + [one("control", k % 100 < 50, k, lost=k % 800 >= 700) for k in range(1200)])
        v = P.rule(P.run(rs))
        self.assertEqual(v["verdict"], "fails")
        self.assertIn("scored 610 and 700 of 800", v["why"])        # the lost-call cost, kept apart
        self.assertIn("gain among scored only +0.", v["why"])        # the answered improvement, kept apart

    def test_a_pending_result_scored_later_does_not_change_the_cohort(self):
        """2. A proposal first recorded as not scored and scored by a later rescore keeps its first outcome."""
        import subprocess
        import unittest.mock
        import proposer_history as P
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
            git("init", "-q", "-b", "proposals")
            path = os.path.join(d, "proposals", "prop-1-0")
            os.makedirs(path)
            with open(os.path.join(path, "result.json"), "w") as f:
                json.dump({"name": "prop-1-0", "task": "adult", "arm": "control", "extract": "not scored", "valid": False}, f)
            git("add", "-A"); git("commit", "-qm", "pending")
            with open(os.path.join(path, "result.json"), "w") as f:
                json.dump({"name": "prop-1-0", "task": "adult", "arm": "control", "extract": "extracted", "valid": True, "mean": 0.9, "over_floor": 0.1}, f)
            git("add", "-A"); git("commit", "-qm", "rescored later")
            with unittest.mock.patch.object(P, "ROOT", d):
                self.assertEqual([r["extract"] for r in P.records("proposals")], ["not scored"])

    def test_a_result_recorded_late_joins_at_the_end(self):
        """Separate agent's check of b2cd35205: an earlier run's results committed after later runs' moved them into the cohort."""
        import subprocess
        import unittest.mock
        import proposer_history as P
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
            git("init", "-q", "-b", "proposals")
            def write(run, arm, valid):
                path = os.path.join(d, "proposals", f"prop-{run}-0")
                os.makedirs(path)
                with open(os.path.join(path, "result.json"), "w") as f:
                    json.dump({"name": f"prop-{run}-0", "task": "adult", "arm": arm, "extract": "extracted", "valid": valid, **({"mean": 0.85, "over_floor": 0.05} if valid else {})}, f)
            for run in range(2, 4):
                write(run, "history", True)
            git("add", "-A"); git("commit", "-qm", "runs 2 and 3")
            write(1, "history", False)
            git("add", "-A"); git("commit", "-qm", "run 1, its record push redone later")
            with unittest.mock.patch.object(P, "ROOT", d), unittest.mock.patch.object(P, "NEED", 2):
                self.assertEqual([r["name"] for r in P.records("proposals") if r["_recorded"] == 0], ["prop-2-0", "prop-3-0"])
                t = P.run(P.records("proposals"))["tasks"]["adult"]["history"]
                self.assertEqual((len(t["gains"]), t["valid"]), (2, 2))   # runs 2 and 3; run 1 came too late to count

    def test_a_rescore_does_not_change_the_cohort(self):
        import subprocess
        import unittest.mock
        import proposer_history as P
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
            git("init", "-q", "-b", "proposals")
            def write(k, valid):
                os.makedirs(os.path.join(d, "proposals", f"prop-1-{k}"), exist_ok=True)
                with open(os.path.join(d, "proposals", f"prop-1-{k}", "result.json"), "w") as f:
                    json.dump({"name": f"prop-1-{k}", "task": "adult", "arm": "history", "valid": valid}, f)
            write(0, False); git("add", "-A"); git("commit", "-qm", "first")
            write(0, True); write(1, True); git("add", "-A"); git("commit", "-qm", "rescore, and a new one")
            with unittest.mock.patch.object(P, "ROOT", d):
                self.assertEqual(sorted((r["name"], r["valid"]) for r in P.records("proposals")), [("prop-1-0", False), ("prop-1-1", True)])
                # a shallow clone cannot say which version came first: refused, not read as the newest
                with tempfile.TemporaryDirectory() as sh:
                    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "proposals", "file://" + d, sh], check=True, capture_output=True)
                    with unittest.mock.patch.object(P, "ROOT", sh):
                        self.assertRaises(RuntimeError, P.records, "origin/proposals")
                        self.assertIn("shallow clone", P.rule(P.run())["why"])
            # a result added only in a merge commit has no commit that adds it in the log: refused, not dropped
            git("checkout", "-q", "-b", "side"); write(4, True); git("add", "-A"); git("commit", "-qm", "side")
            git("checkout", "-q", "proposals"); git("merge", "-q", "--no-ff", "-m", "merge", "side")
            with unittest.mock.patch.object(P, "ROOT", d):
                self.assertEqual(len(P.records("proposals")), 3)   # git log shows a no-ff merge's branch commit: found
                git("checkout", "-q", "-b", "squashy", "proposals~1"); write(5, True)
                git("add", "-A"); git("commit", "-qm", "five")
                git("checkout", "-q", "proposals"); git("merge", "-q", "--no-ff", "--no-commit", "squashy")
                os.makedirs(os.path.join(d, "proposals", "prop-1-6"))
                with open(os.path.join(d, "proposals", "prop-1-6", "result.json"), "w") as f:
                    f.write("{}")
                git("add", "-A"); git("commit", "-qm", "evil merge")
                self.assertRaises(RuntimeError, P.records, "proposals")   # prop-1-6 exists only in the merge commit

    def test_it_reads_both_arms_from_the_branch(self):
        import subprocess
        import unittest.mock
        import proposer_history as P
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
            git("init", "-q", "-b", "proposals")
            for k, arm in enumerate(("history", "control", "packet", None)):
                os.makedirs(os.path.join(d, "proposals", f"prop-1-{k}"))
                with open(os.path.join(d, "proposals", f"prop-1-{k}", "result.json"), "w") as f:
                    json.dump(dict({"name": f"prop-1-{k}", "task": "adult"}, **({"arm": arm} if arm else {})), f, indent=1)
            git("add", "-A"); git("commit", "-qm", "x")
            os.makedirs(os.path.join(d, "proposals", "prop-2-0"))
            open(os.path.join(d, "proposals", "prop-2-0", "result.json"), "w").write("{cut")   # not readable: no proof of anything
            os.makedirs(os.path.join(d, "proposals", "manifests"))
            open(os.path.join(d, "proposals", "manifests", "1.jsonl"), "w").write(json.dumps({"k": 0, "task": "adult", "arm": "history"}) + "\n")
            git("add", "-A"); git("commit", "-qm", "y")
            with unittest.mock.patch.object(P, "ROOT", d):
                plain = {}
                self.assertEqual([r["arm"] for r in P.records("proposals", plain)], ["history", "control"])
                self.assertEqual(plain, {"1": {2, 3}})   # results with no assignment, read as first committed
                self.assertEqual(P.manifests("proposals"), {"1": {0: ("adult", "history")}})
                open(os.path.join(d, "proposals", "manifests", "2.jsonl"), "w").write("{cut\n")
                git("add", "-A"); git("commit", "-qm", "z")
                self.assertRaises(RuntimeError, P.manifests, "proposals")   # unreadable is not absent
                open(os.path.join(d, "proposals", "manifests", "2.jsonl"), "w").write((json.dumps({"k": 0, "task": "adult", "arm": "history"}) + "\n") * 2)
                git("add", "-A"); git("commit", "-qm", "w")
                self.assertRaises(RuntimeError, P.manifests, "proposals")   # a slot listed twice
                self.assertIn("not readable", P.rule(P.run())["why"])   # no such ref: said, not a crash


class TestRunOutside(unittest.TestCase):
    def test_measure(self):
        import run_outside as O
        ok = O.measure(["python3", "-c", "pass"], 10)
        self.assertEqual(ok["exit_code"], 0)
        for k in ("wall_s", "user_s", "sys_s"):
            self.assertIsNotNone(ok[k], k)
        t = O.measure(["python3", "-c", "import time; time.sleep(5)"], 0.5)
        self.assertTrue(t["killed"])
        self.assertEqual(t["reason"], "timeout")
        self.assertIsNotNone(t["kill_s"])
        self.assertIsNotNone(t["wall_s"])
        s = O.measure(["python3", "-c", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"], 10)
        self.assertEqual(s["signal"], 15)
        self.assertIsNone(s["exit_code"])


class TestWorkflowVerdict(unittest.TestCase):
    def test_file_has_plan_run_rule(self):
        import run_one as R
        m, _ = R.load("workflow_verdict")
        self.assertTrue(isinstance(m.PLAN, str) and m.PLAN.strip())
        self.assertIsInstance(m.run(), dict)
        self.assertTrue(callable(m.rule))
        self.assertEqual(m.verdict({"idle_days": 20, "refs": [], "named_by_open_item": False, "shape_twin": False}), "archive")

    def test_triggers_from_text(self):
        import workflow_verdict as W
        sample = ("name: x\non:\n  push:\n    branches: [main]\n  schedule:\n    - cron: '0 1 * * *'\n"
                  "  workflow_dispatch:\njobs:\n  a:\n    runs-on: ubuntu\n")
        self.assertEqual(W.triggers(sample), ["push", "schedule", "workflow_dispatch"])
        self.assertEqual(W.triggers("name: y\non: [push]\njobs: {}\n"), ["push"])

    def test_last_run_days(self):
        import datetime as dt
        import workflow_verdict as W
        now = dt.datetime(2026, 1, 10, 12, 0, tzinfo=dt.timezone.utc)
        self.assertIsNone(W.last_run_days({"workflow_runs": []}, now))
        self.assertEqual(W.last_run_days({"workflow_runs": [{"created_at": "2026-01-07T12:00:00Z"}]}, now), 3)
        runs = [{"created_at": "2026-01-01T00:00:00Z"}, {"created_at": "2026-01-09T12:00:00Z"},
                {"created_at": "2026-01-05T00:00:00Z"}]
        self.assertEqual(W.last_run_days({"workflow_runs": runs}, now), 1)



class TestSkippedBySource(unittest.TestCase):
    """P44's measurement (PR #693, ChatGPT; amended 2026-12-23 for the store of #697)."""

    def test_every_skipped_reason_the_builder_writes_is_classed(self):
        import re
        m, _ = run_one.load("skipped_by_source")
        src = (m.ROOT / "store/build.py").read_text()
        written = set(re.findall(r'insert into skipped values \(\?,\?\)", \([^()]*?, "([^"]+)"\)', src))
        body = src[src.index("def read_peritem("):src.index("def ingest_proposals(")]
        written |= set(re.findall(r'return None, "([^"]+)"', body))   # read_peritem's reasons reach skipped via `bad`
        written |= set(re.findall(r'items, bad = None, "([^"]+)"', src))   # and a recovery that does not check out
        self.assertGreaterEqual(len(written), 25)   # 28 on 2026-12-23
        writes = re.findall(r'insert into skipped values \(\?,\?\)", \([^()]*?, "[^"]+"\)', src)
        self.assertEqual(len(writes) + 1, src.count("into skipped"),   # + 1: read_peritem's reason, written as `bad`
                         "a write into skipped this test cannot read: keep reasons as one-line string literals")
        classed = m.RECOVERABLE | m.INTEGRITY | m.UNREAD_FORMAT | m.MISSING
        self.assertEqual(written - classed, set(), "a reason store/build.py writes is not classed")
        self.assertEqual(classed - written, set(), "a classed reason store/build.py no longer writes")
        self.assertEqual(sum(map(len, (m.RECOVERABLE, m.INTEGRITY, m.UNREAD_FORMAT, m.MISSING))), len(classed))

    def test_report_classes_and_outcomes_known_answer(self):
        import sqlite3
        from contextlib import closing
        from pathlib import Path
        m, _ = run_one.load("skipped_by_source")
        root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, root)
        LIM = '{"as_bytes": 1, "fsize": 1, "nofile": 1}'
        for name, body in {   # runner/results files: excluded only by file name AND an exact schema
                "a/bad.json": '{"accuracy": 0.9}',
                "a/ci/jail-adult.json": '{"mode": "bwrap", "limits": %s}' % LIM,
                "a/reproduce-text.json": '[{"candidate": "majority", "identical": true}]',
                "a/q55-local.json": '{"cpu": "x", "weights": {"label-linear/Zen": "%s"}}' % ("ab" * 32),
                "a/recipes_card.json": '[{"loads": [0], "steps": []}]',
                "a/reproduce-scored.json": '[{"candidate": "m", "identical": true, "accuracy": 0.8}]',   # scored: debt
                "a/reproduce-y/s.json": '{"score": 0.7}',   # a folder named like a non-result: debt
                # GPT's counterexamples (Forge Mail #257): a score beside the expected keys, or nested, is debt
                "a/jail-scored.json": '{"mode": "bwrap", "limits": %s, "accuracy": 0.9}' % LIM,
                "a/recipes_scored.json": '[{"loads": [0], "steps": [], "score": 0.9}]',
                "a/q55-scored.json": '{"weights": {}, "metrics": {"accuracy": 0.9}}',
                "a/recipes_valued.json": '[{"loads": [0], "steps": [[0.93]]}]',   # a value of the wrong kind: debt
                "a/q55-valued.json": '{"weights": {"label-linear/Zen": "0.97"}}',   # not a hash: debt
                "a/q55-short.json": '{"weights": {"label-linear/Zen": "ab"}}'}.items():   # too short for a hash
            (root / "runner/results" / name).parent.mkdir(parents=True, exist_ok=True)
            (root / "runner/results" / name).write_text(body)
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("create table skipped(path text, reason text)")
            db.execute("create table outcome(part text, result text, reason text, mean real)")
            db.executemany("insert into skipped values (?,?)", [
                ("proposals:p1/result.json", "no per-item scores"),
                ("proposals:p2/result.json", "no per-item scores"),
                ("proposals:p3/result.json", "proposal not scored"),
                ("proposals:p4/result.json", "unreadable result.json"),
                ("proposals:p5/peritem.json", "per-item scores for another task or split"),
                *(("runner/results/a/" + n, "no per-candidate results") for n in (
                    "bad.json", "ci/jail-adult.json", "reproduce-text.json", "q55-local.json", "recipes_card.json",
                    "reproduce-scored.json", "reproduce-y/s.json", "jail-scored.json", "recipes_scored.json",
                    "q55-scored.json", "recipes_valued.json", "q55-valued.json", "q55-short.json")),
                ("proposals:p10/result.json", "no per-item scores"),    # nothing left to rerun it from
                ("proposals:p11/result.json", "no per-item scores"),    # a task but no reply
                ("proposals:p12/result.json", "proposal not scored")])  # a reply but no task
            files = {f"proposals:{p}/{f}" for p in ("p1", "p2", "p3") for f in ("result.json", "reply.md", "task")}
            files |= {"proposals:p11/task", "proposals:p12/reply.md"}
            db.executemany("insert into outcome values (?,?,?,?)", [
                ("part:p1", "valid", None, 0.9), ("part:p6", "not valid", "ran, but not above the floor", 0.4),
                ("part:p7", "not valid", "no reason recorded", None), ("part:p9", "not valid", "infer exited 3", None),
                ("part:p8", "no reply", "no model reply", None), ("part:p4", "unreadable", "x", None)])
            r = m.report(m.load_builder(), db, files, root)
            db.execute("insert into skipped values ('x', 'a reason nobody classed')")
            odd = m.report(m.load_builder(), db, files, root)
            db.execute("insert into skipped values ('router-runs', 'router-runs ref not found')")
            missing = m.report(m.load_builder(), db, files, root)
        self.assertEqual(r["by_kind"], {"recoverable": 3, "unread_format": 9, "integrity": 2, "not_a_result": 4,
                                        "no_inputs": 3, "missing": 0})
        self.assertEqual(r["unread_format_by_source"], {"runner/results/a": 9})
        self.assertEqual(r["recoverable_by_source"], {"proposals (no per-item scores)": 2, "proposals (proposal not scored)": 1})
        self.assertEqual(r["outcomes"], {"valid": 1, "not valid": 3, "no reply": 1, "unreadable": 1})
        self.assertEqual(r["not_valid"], {"measured below the floor": 1, "unknown cause": 1, "failed with a recorded cause": 1})
        self.assertEqual(r["total_skipped"], 21)
        cov = {k: {"files": 2, "read": 1, "unread": 1} for k in m.REFS}
        r["coverage"] = odd["coverage"] = missing["coverage"] = cov
        v = m.rule(r)
        self.assertEqual(v["verdict"], "holds")
        for part in ("largest presumed-recoverable source proposals (no per-item scores): 2 of 3",
                     "1 measured below the floor, 1 unknown cause, 1 failed with a recorded cause",
                     "9 files in a shape the builder does not read (an adapter, not a rerun), 3 without rerun inputs, "
                     "2 damaged or mislabelled, 4 not results (21 skipped)",
                     "did not read: proposals 1 of 2, router_runs 1 of 2, worker_runs 1 of 2;", "not completeness"):
            self.assertIn(part, v["why"])
        self.assertNotIn("pilot 1 of 2", v["why"])   # a workspace, reported as such, not as unread evidence
        self.assertIn("pilot workspace: 0 of 2 files are not on main", v["why"])
        self.assertEqual(m.rule(odd)["verdict"], "fails")
        self.assertIn("a reason nobody classed", m.rule(odd)["why"])
        self.assertEqual(m.rule(missing)["verdict"], "invalid")
        for broken in (dict(r, total_skipped=7), dict(r, sources=9), dict(r, coverage={}),
                       dict(r, by_kind=dict(r["by_kind"], integrity=3)), dict(r, recoverable_by_source={"x": 2}),
                       dict(r, not_valid={"unknown cause": 3, "x": 1}), dict(r, by_kind=dict(r["by_kind"], recoverable="3")),
                       dict(r, unread_format_by_source={"runner/results/a": 2})):
            self.assertEqual(m.rule(broken)["verdict"], "fails", broken)
        # a source the builder read nothing from, or verdicts read and none stored, is a silent drop: invalid
        for dropped in (*(dict(r, coverage=dict(cov, **{k: {"files": 2, "read": 0, "unread": 2}})) for k in m.REFS),
                        dict(r, verdicts_read=3, tables={"experiments": 0, "actor_measure": 1}),
                        dict(r, verdicts_read=3, malformed_verdicts=1, tables={"experiments": 1, "actor_measure": 1}),
                        dict(r, calls=5, tables={"actor_measure": 0})):
            self.assertEqual(m.rule(dropped)["verdict"], "invalid", dropped)
        for kept in (dict(r, verdicts_read=3, malformed_verdicts=1, tables={"experiments": 2, "actor_measure": 1}),
                     dict(r, calls=5, tables={"actor_measure": 2}), dict(r, calls=0, tables={"actor_measure": 0})):
            self.assertEqual(m.rule(kept)["verdict"], "holds", kept)
        self.assertEqual(m.rule(dict(r, outcomes={}))["verdict"], "invalid")
        self.assertEqual(m.rule({"error": "missing ref"})["verdict"], "invalid")

    @staticmethod
    def _fixture(p, distinct=True):
        import subprocess
        def git(*args):
            return subprocess.check_output(["git", "-C", str(p), *args], stderr=subprocess.PIPE, text=True).strip()
        def put(files):
            for name, body in files.items():
                f = p / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(body)
            git("add", "-A")
            git("commit", "-qm", "fixture")
        git("init", "-q", "-b", "main")
        git("config", "user.name", "Fixture")
        git("config", "user.email", "fixture@example.invalid")
        ok = '{"task":"adult","extracted":true,"extract":"extracted","reproduced":true,"valid":true,"mean":0.8,"se":0.01}'
        crash = '{"task":"adult","extracted":true,"extract":"extracted","reproduced":false,"valid":false}'
        bits = lambda task, split: '{"task":"%s","split":"%s","n":3,"score_bits":"BQ=="}' % (task, split)
        branches = {
            "proposals": {
                "proposals/p1/result.json": '{"task":"adult","extract":"not scored","valid":false}',   # not scored
                "proposals/p1/prompt.md": "never read",
                "proposals/p1/reply.md": "a reply to rerun", "proposals/p1/task": "adult",
                "proposals/p3/reply.md": "a reply to rerun", "proposals/p3/task": "adult",
                "proposals/p4/task": "adult",   # p4: a task but no reply, so nothing to rerun from
                "proposals/p2/result.json": '{"extract":"not scored"}',      # no valid: unreadable since #697
                "proposals/p3/result.json": ok,                              # valid, no per-item scores
                "proposals/p4/result.json": ok.replace('"valid":true,"mean":0.8', '"valid":false,"mean":0.3'),
                "proposals/p5/result.json": ok, "proposals/p5/peritem.json": bits("adult", "dev"),   # read
                "proposals/p5/reply.md": "an answered call: the builder does not open it",
                "proposals/p6/result.json": '{"task":"adult","extracted":false,"extract":"not extracted: missing block(s): c","valid":false}',
                "proposals/p6/reply.md": "(no reply: status 503: Service Unavailable)",   # read: no reply
                "proposals/p7/result.json": crash,
                "proposals/p7/reproduce.txt": "FAILED: p7 on adult: infer exited 3\n",   # read: its cause
                "proposals/p8/result.json": ok, "proposals/p8/peritem.json": '{"task":"adult","split":"dev","n":20,"score_bits":"AQ=="}',
                "proposals/p9/result.json": ok, "proposals/p9/peritem.json": bits("text", "test"),
                "proposals/p10/result.json": crash.replace('"reproduced":false', '"reproduced":true'),   # no recorded cause
            },
            "router-runs": {
                "experiments/x/1/verdict.json": '{"name":"x","verdict":{"verdict":"holds","why":"fixture"}}',
                "experiments/x/1/result.json": "{}", "bench/run/a.json": "{}"},
            "worker-runs": {"ledger/calls.jsonl": "", "digest/d.md": "unread"},
            "pilot/lgn-20261115": {"audit/2026-11-17/queue.json": '{"items":[]}', "explore/notes.md": "workspace"},
        }
        put({"store/seeds.json": '{"problems":[]}', "runner/results/a/bad.json": "not JSON",
             "runner/results/a/scores.json": '{"accuracy": 0.9, "se": 0.01}',   # a result the builder cannot read
             "runner/results/a/ci/jail-adult.json":   # a jail config: not a result
                 '{"mode": "bwrap", "limits": {"as_bytes": 1, "fsize": 1, "nofile": 1}}',
             "runner/results/a/notes.md": "the builder's *.json glob never sees this"})
        if not distinct:   # the first fixture's shape: every source branch at one commit holding everything
            put({k: v for files in branches.values() for k, v in files.items()})
            for branch in branches:
                git("branch", branch)
            return git, {}
        shas = {}
        for branch, files in branches.items():   # each source on its own commit holding only its own files
            git("checkout", "-q", "--orphan", branch)
            git("rm", "-rqf", ".")
            put(files)
            shas[branch] = git("rev-parse", "HEAD")
            git("checkout", "-q", "main")
        return git, shas

    def test_full_build_of_distinct_pinned_sources(self):
        from pathlib import Path
        m, _ = run_one.load("skipped_by_source")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            git, shas = self._fixture(p)
            # CI's checkout has the sources as origin refs: those win over a stale local branch of the same name
            stale = shas["router-runs"]
            git("update-ref", "refs/remotes/origin/router-runs", stale)
            git("checkout", "-q", "router-runs")
            (p / "bench/run/b.json").write_text("{}")
            git("add", "-A"); git("commit", "-qm", "local only")
            git("checkout", "-q", "main")
            r = m.run(p)
            self.assertEqual(m.rule(r)["verdict"], "holds", r)
            self.assertEqual({k: r["refs"][k] for k in m.REFS},
                             {"proposals": shas["proposals"], "router_runs": stale,
                              "worker_runs": shas["worker-runs"], "pilot": shas["pilot/lgn-20261115"]})
            self.assertEqual(r["by_source"], {
                "proposals (damaged per-item scores)": 1, "proposals (no per-item scores (below the floor))": 1,
                "proposals (no per-item scores)": 1, "proposals (per-item scores for another task or split)": 1,
                "proposals (proposal not scored)": 1, "proposals (unreadable result.json)": 1, "runner/results/a": 3})
            # p1 and p3 have their rerun inputs, p4 none; runner/results/a: bad.json not JSON (integrity), scores.json
            # unread debt, ci/jail-adult.json a jail config
            self.assertEqual(r["by_kind"], {"recoverable": 2, "unread_format": 1, "integrity": 4, "not_a_result": 1,
                                            "no_inputs": 1, "missing": 0})
            self.assertEqual(r["unread_format_by_source"], {"runner/results/a": 1})
            self.assertEqual((r["tables"]["experiments"], r["verdicts_read"]), (1, 1))
            self.assertEqual(r["unknown_reasons"], {})
            self.assertEqual(r["outcomes"], {"no reply": 1, "not scored": 1, "not valid": 3, "unreadable": 1, "valid": 4})
            self.assertEqual(r["not_valid"], {"failed with a recorded cause": 1, "measured below the floor": 1, "unknown cause": 1})
            # traced reads: every result.json, p5/p8/p9's peritem.json, p6's reply.md, p7's reproduce.txt;
            # unread: p1's prompt.md, the answered reply.md of p1, p3 and p5, and p1's and p3's task
            self.assertEqual({k: (c["files"], c["read"], c["unread_by_folder"]) for k, c in r["coverage"].items()}, {
                "proposals": (22, 15, {"proposals/*/prompt.md": 1, "proposals/*/reply.md": 3, "proposals/*/task": 3}),
                "router_runs": (3, 1, {"bench": 1, "experiments": 1}),
                "worker_runs": (2, 1, {"digest": 1}), "pilot": (2, 1, {"explore": 1})})
            self.assertIn("workspace", r["coverage"]["pilot"])
            self.assertEqual(r["coverage"]["pilot"]["not_on_head"], 2)
            why = m.rule(r)["why"]
            self.assertIn("did not read: proposals 7 of 22, router_runs 2 of 3, worker_runs 1 of 2;", why)
            self.assertIn("1 non-JSON runner/results files the builder never looks at", why)
            self.assertEqual(r["calls"], 0)
            self.assertIn("pilot workspace: 2 of 2 files are not on main", why)
            self.assertIn("1 unknown cause", why)
            self.assertFalse((p / "store/forge.db").exists())
            # GPT's reproduction (Forge Mail #257): an ignored file the builder's glob would see must not change the
            # count at the same HEAD and refs
            with open(p / ".git/info/exclude", "a") as f:
                f.write("runner/results/a/ignored.json\n")
            (p / "runner/results/a/ignored.json").write_text('{"accuracy": 0.97}')
            self.assertEqual(git("status", "--porcelain"), "")
            again = m.run(p)
            self.assertEqual((again["total_skipped"], again["by_kind"]), (r["total_skipped"], r["by_kind"]))
            self.assertEqual(git("worktree", "list", "--porcelain").count("worktree "), 1)   # its checkout is removed
            (p / "runner/results/a/ignored.json").unlink()
            # the builder's code is imported from this checkout: an ignored .py in a build input could shadow it
            with open(p / ".git/info/exclude", "a") as f:
                f.write("router/slots/\n")
            (p / "router/slots").mkdir(parents=True)
            (p / "router/slots/__init__.py").write_text("")
            self.assertIn("could shadow", m.run(p)["error"])
            __import__("shutil").rmtree(p / "router")
            # a build that raises still removes its checkout
            from unittest import mock
            real = m.load_builder

            def raising():
                b = real()
                b.build = mock.Mock(side_effect=RuntimeError("build failed"))
                return b
            with mock.patch.object(m, "load_builder", raising):
                self.assertIn("build failed", m.run(p)["error"])
            self.assertEqual(git("worktree", "list", "--porcelain").count("worktree "), 1)
            self.assertEqual(git("status", "--porcelain"), "")
            # a tracked change outside the build inputs (this experiment file in a --draft run) does not block it;
            # one inside them does
            (p / "notes.md").write_text("x"); git("add", "notes.md"); git("commit", "-qm", "notes")
            (p / "notes.md").write_text("changed")
            self.assertNotIn("error", m.run(p))
            (p / "store/seeds.json").write_text('{"problems": []}\n')
            self.assertIn("tracked build inputs have uncommitted changes", m.run(p)["error"])
            git("checkout", "--", "store/seeds.json", "notes.md")
            for d in m.BUILD_INPUTS:   # an untracked file in any build input blocks the run
                (p / d).mkdir(exist_ok=True)
                (p / d / "untracked.json").write_text("{}")
                self.assertIn("untracked build inputs", m.run(p)["error"], d)
                (p / d / "untracked.json").unlink()

    def test_a_source_the_builder_would_drop_silently_is_invalid(self):
        from pathlib import Path
        from unittest import mock
        m, _ = run_one.load("skipped_by_source")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            git, shas = self._fixture(p)
            real = m.load_builder

            def no_spine():
                b = real()
                b._load_worker_spine_mods = lambda: (None, None)
                return b
            with mock.patch.object(m, "load_builder", no_spine):   # worker modules fail to import: no actor rows
                r = m.run(p)
            self.assertIn("does not load", r["error"])
            self.assertEqual(m.rule(r)["verdict"], "invalid")
            git("checkout", "-q", "pilot/lgn-20261115")   # an unparseable queue would be read as an empty one
            (p / "audit/2026-11-17/queue.json").write_text("{not json")
            git("commit", "-qam", "broken queue")
            git("checkout", "-q", "main")
            r = m.run(p)
            self.assertIn("pilot queue.json is not JSON", r["error"])
            self.assertEqual(m.rule(r)["verdict"], "invalid")
            git("checkout", "-q", "pilot/lgn-20261115")   # JSON, but no items list: also read as an empty queue
            (p / "audit/2026-11-17/queue.json").write_text('{"queue": []}')
            git("commit", "-qam", "queue without items")
            git("checkout", "-q", "main")
            self.assertIn("no items list", m.run(p)["error"])

    def test_missing_or_shared_source_refs_are_invalid(self):
        from pathlib import Path
        from unittest import mock
        m, _ = run_one.load("skipped_by_source")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            git, _ = self._fixture(p, distinct=False)
            r = m.run(p)
            self.assertEqual(m.rule(r)["verdict"], "invalid")
            self.assertIn("same commit", r["error"])
            git("branch", "-f", "pilot/lgn-20261115", git("commit-tree", git("write-tree"), "-m", "pilot"))
            self.assertIn("same commit", m.run(p)["error"])   # three of four still shared
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            git, shas = self._fixture(p)
            # one commit standing in for worker-runs and pilot (both files on it), the other two distinct: still invalid
            git("checkout", "-q", "worker-runs")
            (p / "audit/2026-11-17").mkdir(parents=True)
            (p / "audit/2026-11-17/queue.json").write_text('{"items":[]}')
            git("add", "-A"); git("commit", "-qm", "worker-runs and pilot on one commit")
            git("branch", "-f", "pilot/lgn-20261115", "HEAD")
            git("checkout", "-q", "main")
            self.assertIn("same commit", m.run(p)["error"])
            git("branch", "-f", "pilot/lgn-20261115", shas["pilot/lgn-20261115"])
            git("branch", "-f", "worker-runs", shas["worker-runs"])
            self.assertNotIn("error", m.run(p))
            with mock.patch.object(m, "load_builder", side_effect=RuntimeError("cannot load judge.py")):
                self.assertEqual(m.rule(m.run(p))["verdict"], "invalid")   # a builder that refuses: invalid, not a crash
            git("branch", "-D", "worker-runs")
            self.assertIn("missing branch worker-runs", m.run(p)["error"])


class OutsideCalibrate(unittest.TestCase):
    def test_rule_all_nulls_is_invalid(self):
        import outside_calibrate as m
        self.assertTrue(m.PLAN)
        self.assertEqual(m.rule({})["verdict"], "invalid")
        self.assertEqual(m.rule({"kinds": {}, "records": []})["verdict"], "invalid")
        self.assertEqual(m.rule({"kinds": {"noop": {"n": 0}}, "records": []})["verdict"], "invalid")

    def test_run_completes_and_holds(self):
        import json, outside_calibrate as m
        r = m.run()
        text = json.dumps(r)   # JSON-able; no secrets in it
        self.assertNotIn("api_key", text)
        self.assertEqual(len(r["records"]), 60)   # 3 kinds x 20 runs, no paid or GPU calls
        self.assertEqual(m.rule(r)["verdict"], "holds")


class OutsideRunOne(unittest.TestCase):
    def test_run_one_records_a_named_child(self):
        import run_outside as m
        with tempfile.TemporaryDirectory() as out:
            r = m.run_one("no_such_experiment_name", out)
            self.assertTrue(r["exit_code"] is not None or r["signal"] is not None)
            self.assertIsInstance(r["wall_s"], (int, float))
            self.assertGreater(r["wall_s"], 0)
            for f in ("user_s", "sys_s", "peak_rss_kb"):
                if r[f] == 0:
                    self.fail(f"{f} read as 0 where it should be null or nonzero")

class OutsideCompare(unittest.TestCase):
    def test_key_names_are_telemetry_s(self):
        import outside_compare as m
        for k in m.SELF_KEYS:
            self.assertIn(k, run_one.Telemetry.FIELDS)

    def test_stub_rule_is_invalid(self):
        import json, outside_compare as m
        self.assertTrue(m.PLAN)
        json.dumps(m.run())
        self.assertEqual(m.rule(m.run())["verdict"], "invalid")

    def test_agree(self):
        import outside_compare as m
        self_rec = {"wall_s": 1.0, "self_cpu_user_s": 0.5, "self_cpu_system_s": 0.1}
        outside = {"wall_s": 1.2, "user_s": 0.6, "sys_s": 0.2}
        ok, why = m.agree(self_rec, outside, 0.05)
        self.assertIs(ok, True)
        self.assertIsInstance(why, str)
        heavy = dict(self_rec, self_cpu_user_s=2.0)
        ok, why = m.agree(heavy, outside, 0.05)
        self.assertIs(ok, False)
        self.assertIn("CPU", why)
        gone = dict(outside, user_s=None)
        ok, why = m.agree(self_rec, gone, 0.05)
        self.assertIsNone(ok)
        self.assertIsInstance(why, str)
        self.assertIn("user_s", why)

    def test_rule(self):
        import outside_compare as m
        good = {"wall_s": 1.0, "self_cpu_user_s": 0.5, "self_cpu_system_s": 0.1}
        out = {"wall_s": 1.2, "user_s": 0.6, "sys_s": 0.2}

        def pairs(n):
            return [{"self": dict(good), "outside": dict(out)} for _ in range(n)]
        cal = {"overhead_wall_s_p50": 1.0}
        self.assertEqual(m.rule({"pairs": pairs(19), "calibration": cal})["verdict"], "invalid")
        bad = pairs(20)
        bad[3]["outside"]["user_s"] = None
        self.assertEqual(m.rule({"pairs": bad, "calibration": cal})["verdict"], "fails")
        explained = pairs(20)
        explained[3]["outside"]["user_s"] = None
        explained[3]["outside"]["reasons"] = {"user_s": "no wait4"}
        self.assertEqual(m.rule({"pairs": explained, "calibration": cal})["verdict"], "holds")
        self.assertEqual(m.rule({"pairs": pairs(20), "calibration": cal})["verdict"], "holds")

    def test_pair_runs_and_rule(self):
        import outside_compare as m
        good = {"wall_s": 1.0, "self_cpu_user_s": 0.5, "self_cpu_system_s": 0.1}
        out = {"wall_s": 1.2, "user_s": 0.6, "sys_s": 0.2}

        def pairs(n):
            return [{"self": dict(good), "outside": dict(out)} for _ in range(n)]
        cal = {"overhead_wall_s_p50": 1.0}
        j = m.pair_runs([dict(out)] * 19, [dict(good)] * 19)
        self.assertEqual(j["agree_share"], 1.0)
        self.assertEqual(j["missing"], {"self": {}, "outside": {}})
        self.assertEqual(m.rule({"pairs": pairs(19), "calibration": cal})["verdict"], "invalid")
        mixed = pairs(20)
        mixed[0]["self"] = dict(good, self_cpu_user_s=2.0)   # one disagreement, every reading readable
        v = m.rule({"pairs": mixed, "calibration": cal})
        self.assertEqual(v["verdict"], "holds")
        self.assertIn("0.95", v["why"])
        nulled = pairs(20)
        nulled[3]["outside"]["user_s"] = None   # null with no reason: fails, never read as 0
        self.assertEqual(m.rule({"pairs": nulled, "calibration": cal})["verdict"], "fails")
        explained = pairs(20)
        explained[3]["outside"]["user_s"] = None
        explained[3]["outside"]["reasons"] = {"user_s": "no wait4"}
        self.assertEqual(m.rule({"pairs": explained, "calibration": cal})["verdict"], "holds")
        jm = m.pair_runs([dict(out) for _ in range(20)], [dict(good, self_cpu_user_s=2.0) for _ in range(20)])
        self.assertEqual(jm["agree_share"], 0.0)
        self.assertEqual(jm["missing"]["self"], {})

    def test_observer_arms(self):
        import outside_compare as m
        bare = ["python3", "-I", "-c", "import subprocess,sys\nsubprocess.run([sys.executable,'-I','-c','pass'])"]
        r = m.run(n=2, bare_argv=bare)
        for k in ("telemetry_off_median_s", "telemetry_on_median_s"):
            self.assertIsInstance(r[k], (int, float))
        self.assertAlmostEqual(r["observer_effect"], r["telemetry_on_median_s"] - r["telemetry_off_median_s"], places=5)


class SplitterHoldReplay(unittest.TestCase):
    """experiments/splitter_hold_replay.py: re-asks after a 'nothing worker-sized' mark, grouped by whether the goal changed."""

    def test_pairs_groups_and_rule(self):
        import splitter_hold_replay as m
        goal = lambda nxt, kids=(): {"items": [{"id": "G", "title": "t", "next": nxt, "kind": "build", "status": "open"}]
                                     + [{"id": k, "split_from": "G", "status": s} for k, s in kids]}
        qs = {"a": goal("n1"), "b^": goal("n1"), "c^": goal("n2"), "b": goal("n1"), "d^": goal("n2", [("K1", "done")])}
        ev = [("a", 0, "G", False, []), ("b", 7 * 86400, "G", False, []), ("c", 14 * 86400, "G", True, ["K1"]),
              ("d", 21 * 86400, "G", False, [])]
        final = {"items": [{"id": "K1", "split_from": "G", "runs": [{"outcome": "accept"}, {"outcome": "confirm"}]},
                           {"id": "K9", "split_from": "H", "runs": [{"outcome": "confirm"}]}]}
        r = m.run(ev=ev, queue_at=lambda rev: qs.get(rev), blobs=[(10 * 86400, "x")], final=final)
        rows = [(p["reask"], p["changed"], p["code_changed"], p["yielded"], p["passed_gate"], p["landed"]) for p in r["pairs"]]
        # b: nothing changed; c: next changed, the splitter changed, it yielded K1, which passed the gate and landed;
        # d follows a yield, so it is no re-ask after a mark
        self.assertEqual(rows, [("b", False, False, False, False, False), ("c", True, True, True, True, True)])
        self.assertEqual((r["reasks"], r["changed"]["n"], r["unchanged"]["n"], r["last_ask_was_nothing"]), (2, 1, 1, 1))
        self.assertEqual((r["strata"]["full_hold"]["changed"]["n"], r["strata"]["early"]["unchanged"]["n"],
                          r["strata"]["first_per_goal"]["unchanged"]["n"]), (1, 0, 1))
        # an item another goal made in the same commit is not credited to this one
        self.assertFalse(m.reached(final, ["K9"], "G", ("confirm",)))
        self.assertTrue(m.reached({"items": [{"id": "K1", "split_from": "G"}, {"id": "K2", "split_from": "G", "blocked_by": ["K1"],
                                                                              "runs": [{"outcome": "verdict"}]}]}, ["K1"], "G", ("verdict",)))
        group = lambda n, y: {"n": n, "yielded": y, "share": round(y / n, 3)}
        self.assertEqual(m.rule({"changed": group(14, 10), "unchanged": group(40, 2)})["verdict"], "invalid")
        self.assertEqual(m.rule({"changed": group(20, 12), "unchanged": group(40, 4)})["verdict"], "holds")
        v = m.rule({"changed": group(20, 8), "unchanged": group(40, 14)})
        self.assertEqual(v["verdict"], "fails")
        self.assertTrue(v["why"].startswith("clock"))
        self.assertTrue(m.rule({"changed": group(20, 2), "unchanged": group(40, 4)})["why"].startswith("neither"))

    def test_supply_reasons_and_rule(self):
        import splitter_supply_replay as m, datetime as dt
        now = dt.datetime(2026, 12, 20, 12, tzinfo=dt.timezone.utc)
        q = {"items": [
            {"id": "G1", "status": "open", "kind": "build", "split_tried": "2026-12-18T00:00:00Z"},           # cooldown
            {"id": "G2", "status": "open", "kind": "build"},                                                  # busy
            {"id": "K1", "status": "open", "split_from": "G2"},
            {"id": "G3", "status": "open", "kind": "build", "work_types": {"analysis": 0.9}},               # type rule
            {"id": "G7", "status": "open", "kind": "build", "work_types": {"held": 0.9}},                   # hard: not now
            {"id": "G4", "status": "open", "kind": "build", "blocked_by": ["X"]}, {"id": "X", "status": "open"},   # hard
            {"id": "G5", "status": "open", "kind": "build", "needs": "the owner"},                          # hard: owner
            {"id": "G6", "status": "open", "kind": "build"}]}                                               # askable
        rs = {g: m.reasons(q, g, now) for g in ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G9")}
        self.assertEqual(rs["G7"], {"not_now"})
        self.assertEqual(rs["G1"], {"cooldown"})
        self.assertEqual(rs["G2"], {"busy"})
        self.assertEqual(rs["G3"], {"type"})
        self.assertIn("blocked", rs["G4"])
        self.assertIn("owner", rs["G5"])
        self.assertEqual((rs["G6"], rs["G9"]), (set(), {"missing"}))
        self.assertEqual(m.reasons(q, "G1", now, cooldown_days=1), set())
        self.assertTrue(m.askable(rs["G2"], {"lift": {"busy"}}))
        self.assertFalse(m.askable(rs["G4"], {"lift": {"busy", "type"}}))   # a hard reason is never lifted
        summ = lambda never: {k: {"goals_gaining": never + ["z"], "never_asked_gaining": never if k == "combined" else [],
                                  "goal_days": 0} for k in ["askable"] + list(m.RELAXATIONS)}
        r = {"snapshots": 18, "non_owner": ["a"] * 15, "summary": summ(["a"])}
        self.assertEqual(m.rule(r)["verdict"], "holds")
        self.assertEqual(m.rule(dict(r, summary=summ([])))["verdict"], "fails")   # gains only among goals already asked
        self.assertEqual(m.rule(dict(r, snapshots=9))["verdict"], "invalid")
        # run(): injected snapshots; G1 asked in the window, so its cooldown gain is not a never-asked gain
        t1 = dt.datetime(2026, 12, 20, 12, tzinfo=dt.timezone.utc)
        cohort = {"items": [dict(i, id={"G1": "P5c", "G2": "P5d", "K1": "K1", "G3": "Q70"}.get(i["id"], i["id"])) | (
            {"split_from": "P5d"} if i["id"] == "K1" else {}) for i in q["items"]]}
        orig = (m.PIN, m.COHORT)
        try:
            m.PIN, m.COHORT = "pin", ("P5c", "P5d", "Q70")
            out = m.run(snapshots=[(t1, "a")], queue_at=lambda rev: cohort,
                        ev=[("h", t1.timestamp(), "P5c", False, [])], final=cohort)
        finally:
            m.PIN, m.COHORT = orig
        self.assertEqual(out["asked"], ["P5c"])
        self.assertEqual(out["summary"]["cooldown_off"]["goals_gaining"], ["P5c"])
        self.assertEqual(out["summary"]["combined"]["never_asked_gaining"], ["P5d", "Q70"])

    def test_selection_replay(self):
        import splitter_selection_replay as m, splitter_supply_replay as sup, datetime as dt
        t = dt.datetime(2026, 12, 20, 12, tzinfo=dt.timezone.utc)
        q = {"items": [
            {"id": "P5d", "status": "open", "kind": "build", "value": "high"},
            {"id": "K71", "status": "open", "split_from": "P5d", "code": {"files": ["a.py"]}},     # busy, and a job itself
            {"id": "Q70", "status": "open", "kind": "build", "value": "high", "work_types": {"analysis": 0.9}},   # type
            {"id": "A1", "status": "open", "kind": "build", "value": "medium"},
            {"id": "A2", "status": "open", "kind": "build", "value": "low", "split_tried": "2026-12-19T00:00:00Z"},   # cooldown
            {"id": "P3", "status": "open", "kind": "build", "value": "low"},
            {"id": "D1", "status": "done", "kind": "build"}]}
        cons, skip = m.considered(q, t)
        self.assertEqual(set(cons), {"P5d", "Q70", "A1", "A2", "P3"})     # K71 is a job, D1 closed
        for g, rs in cons.items():
            self.assertEqual(rs, sup.reasons(q, g, t), g)
        self.assertEqual(m.ranked(q, ["P3", "A1"]), ["A1", "P3"])
        self.assertEqual(m.ranked(q, ["P3", "A1"], outside_first=True), ["P3", "A1"])
        out = m.run(revs=[(t, "a"), (t + dt.timedelta(hours=1), "b")], queue_at=lambda rev: q,
                    ev=[("h", t.timestamp(), "A1", False, [])])
        p1 = out["part1"]
        self.assertEqual(out["slot_rows"][0]["baseline"], ["A1", "P3"])
        self.assertEqual((p1["busy_off"]["targets_picked"], p1["type_off"]["targets_picked"]), (["P5d"], ["Q70"]))
        self.assertEqual(p1["both"]["newly_picked_goal_slots"], {"P5d": 2, "Q70": 2})
        self.assertEqual(out["slot_rows"][0]["asked"], ["A1"])               # the commit at t is slot 0's ask
        self.assertEqual(out["slot_rows"][1]["asked"], [])
        self.assertEqual(out["slot_rows"][0]["held_by_children"], ["P5d"])   # K71 open under P5d
        self.assertEqual(p1["busy_off"]["targets_in_asked_slots_not_held_by_children"], {})
        self.assertEqual(p1["both"]["targets_in_asked_slots_not_held_by_children"], {"Q70": 1})
        self.assertEqual(p1["both"]["target_rank"]["Q70"], {"slots": 2, "best": 2, "median": 2})
        self.assertEqual({k: v for k, v in out["fidelity"].items() if k != "from_dec24"},
                         {"slots_with_ask": 1, "asks": 1, "asks_in_baseline_top6": 1, "slots_exact": 0, "baseline_slots_without_ask": 1})
        self.assertEqual(out["fidelity"]["from_dec24"]["asks"], 0)
        from unittest import mock
        log = ("h3 1100 generator gate: x\nh4 1130 splitter: y\nh5 1140 generator gate: z\n"
               "h2 1050 generator gate: w\nh1 1000 queue: a\n")
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout=log)):
            at = lambda s: dt.datetime.fromtimestamp(s, dt.timezone.utc)
            got = [h for _, h in m.revs_for([at(900), at(1000), at(1120), at(1300)])]
        self.assertEqual(got, [None, "h3", "h3", "h5"])   # moves through gate commits within 120 s, never past splitter:
        self.assertEqual(out["part2"]["current_1"], {"picks": 1, "distinct": 1, "outside_picks": 0, "repeat_days": 0, "top": [("A1", 1)]})
        self.assertEqual(out["part2"]["outside_first_1"]["outside_picks"], 1)
        self.assertEqual(out["part2"]["observed"]["picks"], 1)
        self.assertEqual(m.rule(dict(out, slots=1666))["verdict"], "holds")
        self.assertEqual(m.rule(out)["verdict"], "invalid")
        quiet = m.run(revs=[(t, "a")], queue_at=lambda rev: q, ev=[("h", (t + dt.timedelta(hours=2)).timestamp(), "A1", False, [])])
        self.assertEqual(m.rule(dict(quiet, slots=1666))["verdict"], "fails")   # no slot made an ask: nothing reaches a real call

    def test_type_predicate_replay(self):
        import splitter_type_predicate_replay as m, datetime as dt
        t = dt.datetime(2026, 12, 25, 12, tzinfo=dt.timezone.utc)
        q = {"items": [
            {"id": "A1", "status": "open", "kind": "build", "value": "low"},
            {"id": "T1", "status": "open", "kind": "build", "value": "high", "work_types": {"data": 0.8}},     # type, landed child
            {"id": "T2", "status": "open", "kind": "build", "value": "high", "work_types": {"analysis": 0.8}}, # type, no landed child
            {"id": "C1", "status": "done", "split_from": "T1", "code": {"files": ["a.py"]},
             "runs": [{"at": "2026-12-20T00:00:00Z", "outcome": "confirm", "result": "PR #9 merged"}]},
            {"id": "C2", "status": "done", "split_from": "T2", "code": {"files": ["b.py"]},
             "runs": [{"at": "2026-12-20T00:00:00Z", "outcome": "decide_done", "result": "closed by rule"},
                      {"at": "2026-12-26T00:00:00Z", "outcome": "merged", "result": "too late"}]}]}
        self.assertEqual(set(m.landed_children(q, t)), {"T1"})       # C2 lands only after the slot
        out = m.run(revs=[(t, "a")], queue_at=lambda rev: q, ev=[("h", t.timestamp(), "A1", False, [])])
        row = out["slot_rows"][0]
        self.assertEqual((row["admitted"], row["comparison"]), (["T1"], ["T2"]))
        self.assertEqual((row["baseline"], row["predicate"], row["type_off"]), (["A1"], ["T1", "A1"], ["T1", "T2", "A1"]))
        self.assertEqual(out["predicate"]["first_asked_slot_from_dec24"], {"T1": t.isoformat()})
        self.assertEqual(out["comparison"]["first_asked_slot_from_dec24"], {"T2": t.isoformat()})
        self.assertEqual(out["evidence"]["T1"]["child"], "C1")
        self.assertEqual(m.rule(dict(out, slots=1666))["verdict"], "holds")
        self.assertEqual(m.rule(out)["verdict"], "invalid")
        quiet = m.run(revs=[(t, "a")], queue_at=lambda rev: q, ev=[])
        self.assertEqual(m.rule(dict(quiet, slots=1666))["verdict"], "fails")

    def test_hold_label_shadow(self):
        import hold_label_shadow as m, classify as CL
        exp = {"items": {"H1": {"disposition": "hold", "owner_hold": True}, "H2": {"disposition": "hold"},
                         "R1": {"disposition": "release"}, "R2": {"disposition": "release"}, "A1": {"disposition": "ambiguous"}}}
        rel, hold = {"build": 0.8}, {"held": 0.9}
        def item(gid, arms):
            i = {"id": gid, "title": "t", "next": "n " + gid, "status": "open", "work_types": {"held": 0.9}}
            i["work_types_shadow"] = {a: {"types": t} for a, t in arms.items()}
            return i
        def build(spec):
            q = {"items": [item(g, arms) for g, arms in spec.items()]}
            for i in q["items"]:
                for a, e in i["work_types_shadow"].items():
                    e["key"] = CL.shadow_key(i, q, a)
            return q
        q0 = build({})
        full = {"H1": {"short": hold, "long": hold, "long_state": hold}, "H2": {"short": hold, "long": hold, "long_state": hold},
                "R1": {"short": hold, "long": rel, "long_state": rel}, "R2": {"short": hold, "long": hold, "long_state": rel},
                "A1": {"short": rel}}
        r = m.run(build(full), exp, today="2027-01-05")
        self.assertEqual(r["arms"]["long_state"]["recovered"], ["R1", "R2"])
        self.assertEqual(r["pairs"]["short->long"], {"gains": ["R1"]})
        self.assertEqual(r["pairs"]["long->long_state"], {"gains": ["R2"]})
        self.assertEqual(r["arms"]["short"]["ambiguous_released"], ["A1"])
        self.assertEqual(m.rule(r)["verdict"], "holds")                       # ambiguous A1 incomplete: does not block
        # GPT #379 counterexample: an owner hold never observed cannot be passed over
        r = m.run(build(dict(full, H1={"short": hold})), exp)
        self.assertEqual(m.rule(r)["verdict"], "invalid")
        self.assertIn("H1", m.rule(r)["why"])
        # a partial triple with an unsafe long_state release fails at once
        r = m.run(build(dict(full, H2={"long_state": rel})), exp)
        self.assertEqual(m.rule(r)["verdict"], "fails")
        # an answer kept from before an input change is stale, so unknown
        q = build(full)
        q["items"][0]["next"] = "changed"
        r = m.run(q, exp)
        self.assertEqual(r["arms"]["long_state"]["unknown"], ["A1", "H1"])
        self.assertEqual(m.rule(r)["verdict"], "invalid")
        # only one release recovered by long_state: safe but not enough
        r = m.run(build(dict(full, R2={"short": hold, "long": hold, "long_state": hold})), exp)
        self.assertEqual(m.rule(r)["verdict"], "fails")
        self.assertEqual(r["pairs"]["long->long_state"], {})
        frozen = json.load(open(m.EXPECTED))
        self.assertEqual(len(frozen["items"]), 22)
        self.assertEqual(sorted(k for k, v in frozen["items"].items() if v.get("owner_hold")), ["P14", "P15", "P17", "P18"])
        self.assertEqual(collections.Counter(v["disposition"] for v in frozen["items"].values()),
                         {"hold": 10, "release": 4, "ambiguous": 8})
        # drift is reported, never folded into the verdict
        exp2 = {"items": dict(exp["items"], R1={"disposition": "release", "open_blockers": ["B1"]})}
        q = build(full)
        q["items"].append({"id": "B1", "status": "done"})
        r = m.run(q, exp2, today="2027-01-05")
        self.assertEqual(r["drift"], {"R1": ["blocker B1 done"]})
        # GPT #381: a current key shows what the model saw, not that the frozen answer still applies
        self.assertEqual(m.rule(r)["verdict"], "invalid")
        self.assertTrue(m.rule(r)["why"].startswith("inconclusive for adoption: the evidence behind R1 moved"))
        self.assertIn("drift since the pin: R1 blocker B1 done", m.rule(r)["why"])
        # GPT #381's case: two releases newly blocked, text unchanged; long_state holds them and recovers the other two
        exp3 = {"items": {g: dict(v, state_sha=__import__("hashlib").sha256(CL.state(i, q0).encode()).hexdigest()[:16])
                          for g, v in exp["items"].items() for i in build(full)["items"] if i["id"] == g}}
        q = build(dict(full, R1={"short": hold, "long": rel, "long_state": hold}, R2={"short": hold, "long": hold, "long_state": hold}))
        for i in q["items"]:
            if i["id"] in ("R1", "R2"):
                i["blocked_by"] = ["X9"]
        q["items"].append({"id": "X9", "status": "open"})
        for i in q["items"]:
            for a, e in (i.get("work_types_shadow") or {}).items():
                e["key"] = CL.shadow_key(i, q, a)
        r = m.run(q, exp3, today="2027-01-05")
        self.assertIn("state changed (blockers, children or latest run)", r["drift"]["R1"])
        self.assertNotEqual(m.rule(r)["verdict"], "holds")
        # the unsafe stop still comes first, drift or not
        r = m.run(build(dict(full, H2={"long_state": rel})), exp2, today="2027-01-05")
        self.assertEqual(m.rule(r)["verdict"], "fails")
        # a required goal relabelled out of a hold cannot complete: named while pending, the evaluation ends at the cutoff
        q = build(dict(full, H1={"short": hold}))
        q["items"][0]["work_types"] = {"build": 0.9}
        r = m.run(q, exp, today="2027-01-05")
        self.assertTrue(m.rule(r)["why"].startswith("pending: "))
        self.assertIn("cannot complete: H1", m.rule(r)["why"])
        r = m.run(q, exp, today=m.CUTOFF)
        self.assertEqual(m.rule(r)["verdict"], "invalid")
        self.assertTrue(m.rule(r)["why"].startswith("ended at the"))

    def test_fisher(self):
        import splitter_hold_replay as m
        self.assertAlmostEqual(m.fisher_greater(3, 0, 0, 3), 0.05, places=4)   # 1 / C(6,3)
        self.assertEqual(m.fisher_greater(0, 3, 3, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
