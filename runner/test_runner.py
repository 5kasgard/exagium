"""Tests for the contract's untrusted-byte paths: python3 -m unittest runner/test_runner.py (stdlib + numpy)."""
import json, os, re, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import records  # noqa: E402

SAT_CHECK = os.path.join(REPO, "tasks", "sat", "check.py")
LABEL_CHECK = os.path.join(HERE, "checkers", "label.py")


def run_check(checker, ins, keys, out_bytes):
    with tempfile.TemporaryDirectory() as d:
        p = lambda n: os.path.join(d, n)
        records.write(p("in"), ins); records.write(p("key"), keys)
        open(p("out"), "wb").write(out_bytes)
        r = subprocess.run([sys.executable, "-I", checker, p("in"), p("key"), p("out")], capture_output=True, text=True)
    return r.returncode, [json.loads(x) for x in r.stdout.splitlines()]


def sat_instance(n, clauses):
    lits = [l & 0xFF for c in clauses for l in c]
    return bytes([n, len(clauses) % 256, len(clauses) // 256] + lits)


class Records(unittest.TestCase):
    def test_roundtrip(self):
        recs = [b"", b"a", bytes(range(256)) * 3]
        self.assertEqual(records.unpack(records.pack(recs)), recs)

    def test_rejects(self):
        good = records.pack([b"ab", b"c"])
        for bad, kw in ((good[:-1], {}), (good + b"\x01", {}), (good, {"max_len": 1}), (good, {"count": 3}),
                        (good, {"count": 1})):
            with self.assertRaises(ValueError):
                records.unpack(bad, **kw)


class LabelChecker(unittest.TestCase):
    def test_scores(self):
        rc, s = run_check(LABEL_CHECK, [b"x", b"y"], [b"\x01", b"\x02"], records.pack([b"\x01", b"\x03"]))
        self.assertEqual((rc, [x["score"] for x in s]), (0, [1, 0]))

    def test_malformed(self):
        for out in (records.pack([b"\x01"]), records.pack([b"\x01", b"\x02\x02"]), b"\x05\x00"):
            rc, _ = run_check(LABEL_CHECK, [b"x", b"y"], [b"\x01", b"\x02"], out)
            self.assertEqual(rc, 1, out)


class SatChecker(unittest.TestCase):
    inst = sat_instance(3, [[1, 2, -3], [-1, 2, 3]])

    def test_solved_and_not(self):
        rc, s = run_check(SAT_CHECK, [self.inst] * 3, [b""] * 3,
                          records.pack([bytes([0, 1, 0]), bytes([1, 0, 0]), bytes([1, 0, 1])]))
        self.assertEqual(rc, 0)
        self.assertEqual([x["score"] for x in s], [1, 0, 1])
        self.assertEqual(s[1]["satisfied"], 0.5)

    def test_malformed_item_scores_zero(self):
        rc, s = run_check(SAT_CHECK, [self.inst] * 2, [b""] * 2, records.pack([bytes([0, 1]), bytes([0, 2, 0])]))
        self.assertEqual(rc, 0)
        self.assertEqual([x["malformed"] for x in s], [True, True])
        self.assertEqual([x["score"] for x in s], [0, 0])

    def test_wrong_count(self):
        rc, _ = run_check(SAT_CHECK, [self.inst] * 2, [b""] * 2, records.pack([bytes([0, 1, 0])]))
        self.assertEqual(rc, 1)


class NoTaskCodeInRunner(unittest.TestCase):
    def test_runner_names_no_task(self):
        src = open(os.path.join(HERE, "run.py")).read()
        names = [n for n in os.listdir(os.path.join(REPO, "tasks")) if os.path.isdir(os.path.join(REPO, "tasks", n))]
        self.assertTrue(names)
        for n in names:
            # a task name inside a string or a path ('sat', "text", /adult/), not Python's own text=True
            self.assertIsNone(re.search(r"""['"/]""" + re.escape(n) + r"""['"/.]""", src), f"run.py names task {n}")




class ContractEquivalenceCheck(unittest.TestCase):
    """GLM F064: the contract names the equivalence check and must describe it below."""
    def test_equivalence_check_is_described(self):
        text = open(os.path.join(HERE, "CONTRACT.md")).read()
        self.assertNotRegex(text, r"(?i)equivalence check below")
        self.assertRegex(text, r"(?m)^## Equivalence check$")
        section = text.split("## Equivalence check", 1)[1]
        self.assertIn("local/*.pred", section)
        self.assertIn("out-of-band", section)


class ContractFloor(unittest.TestCase):
    """GLM F065: the floor is reported, not enforced; run.py consumes no floor gate."""
    def test_floor_is_reported_not_enforced(self):
        text = open(os.path.join(HERE, "CONTRACT.md")).read()
        self.assertIn("reported, not enforced", text)
        self.assertNotRegex(text, r"must beat to count")


class CounterExit(unittest.TestCase):
    """GLM F051: count.py exits 1 when reps differ, stdout differs between reps or counting could be switched off;
    the runner took that as a count. Only exit 0 counts now."""
    def test_exit_1_is_not_a_count(self):
        import types
        from unittest import mock
        import run as R
        line = b'{"reps": [{"counts": {"Ir": 5}, "stdout_sha256": "x"}], "digest_sha256": "y"}\n'
        fake = types.SimpleNamespace(returncode=1, stdout=line, stderr=b"reps differ")
        c = {"name": "c", "exe": __file__, "weights_path": __file__}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(R.subprocess, "run", return_value=fake), \
                mock.patch.object(R.J, "jail", return_value=fake):
            inp = os.path.join(d, "in.rec"); open(inp, "wb").close()
            with self.assertRaisesRegex(R.Failed, "counter failed \\(exit 1\\)"):
                R.count(c, inp, 0, d)


class ReadmeListsAllCandidates(unittest.TestCase):
    """GLM F066: the Parts section of runner/README.md must list every candidate family in runner/candidates/."""
    def test_readme_lists_all_candidates(self):
        cand_dir = os.path.join(HERE, "candidates")
        # a family is a folder with its train.py; a folder made ready for a worker before the candidate exists
        # (online-logreg, PR #271 for K99) is not one yet, the same rule as propose.families() (PR #275)
        families = sorted([d for d in os.listdir(cand_dir)
                           if os.path.isfile(os.path.join(cand_dir, d, "train.py"))])
        self.assertEqual(len(families), 15, f"expected 15 families, found {families}")   # proof-unknown (K123); lean-sorry, lean-tactics (P34)
        readme = open(os.path.join(HERE, "README.md")).read()
        # Extract the candidates line from the Parts section
        m = re.search(r"`candidates/`:([^.\n]+)", readme)
        self.assertIsNotNone(m, "candidates line not found in README")
        listed = [x.strip(" `,") for x in m.group(1).split() if x.strip(" `,")]
        for f in families:
            self.assertIn(f, listed, f"{f} missing from README candidates list")


class Controls(unittest.TestCase):
    """GLM F052/F053: known-bad candidates kept in runner/controls/, each caught by an end-to-end run on 2026-11-21
    (runner/results/2026-11-21-glm-guards/). They need valgrind and the jail, so CI checks only that they exist."""
    def test_controls_present(self):
        for c in ("ctl-pos", "ctl-n0", "ctl-cnt"):
            self.assertTrue(os.path.exists(os.path.join(HERE, "controls", c, "infer.c")), c)

    def test_duplicate_names_refused(self):
        import run as R
        a = type("A", (), {"task": "optdigits", "data": "/nonexistent", "cand": ["majority", "majority"]})
        with mock_task(R):
            with self.assertRaisesRegex(R.Failed, "unique"):
                R.prepare(a)


class SatWalksatMalformedLiteral(unittest.TestCase):
    """GLM F071: a literal naming a variable >= n is malformed input, not an uninitialized read."""
    def test_literal_out_of_range_is_rejected(self):
        src = os.path.join(HERE, "candidates", "sat-walksat", "infer.c")
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "infer")
            subprocess.run([os.environ.get("CC", "cc"), "-O2", "-o", exe, src], check=True)
            weights = os.path.join(d, "weights.bin")
            inp = os.path.join(d, "in.rec")
            open(weights, "wb").write(bytes(8))  # noise 0, max flips 0
            open(inp, "wb").write(records.pack([bytes([1, 1, 0, 2, 1, 1])]))  # n=1, literal 2 > n
            r = subprocess.run([exe, weights, inp, "1"], capture_output=True)
        self.assertNotEqual(r.returncode, 0)


class KnnWiderGrid(unittest.TestCase):
    """K16: the kNN grid goes past 15 and k selection uses the tuning split only."""
    def test_grid_and_tuning_selection(self):
        import importlib.util
        import struct
        import numpy as np

        path = os.path.join(HERE, "candidates", "label-knn", "train.py")
        spec = importlib.util.spec_from_file_location("label_knn_train", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertGreater(max(mod.KS), 15)

        card = {"classes": 2, "input": {"bytes": 1, "types": ["categorical"]}}
        ins = [bytes([i]) for i in range(10)]
        keys = [b"\x00"] * 8 + [b"\x01"] * 2       # tuning split is the last 2 items
        chosen = max(mod.KS)
        calls = []

        def fake_predict(cost, ref_X, ref_y, Q, k, C):
            calls.append((len(ref_X), len(Q), k))
            # only `chosen` is right, and only when scored on the 2-item tuning split
            return np.ones(len(Q), dtype=np.int64) if k == chosen and len(Q) == 2 else np.zeros(len(Q), dtype=np.int64)

        old_predict = mod.predict
        with tempfile.TemporaryDirectory() as d:
            p = lambda n: os.path.join(d, n)
            open(p("card.json"), "w").write(json.dumps(card))
            open(p("train.in"), "wb").write(records.pack(ins))
            open(p("train.key"), "wb").write(records.pack(keys))
            mod.predict = fake_predict
            old_argv = sys.argv
            try:
                sys.argv = ["train.py", p("card.json"), p("train.in"), p("train.key"), p("weights.bin")]
                mod.main()
            finally:
                mod.predict = old_predict
                sys.argv = old_argv
            out = open(p("weights.bin"), "rb").read()

        magic, d, n, C, k = struct.unpack_from("<5i", out)
        self.assertEqual(k, chosen)
        self.assertTrue(calls)
        self.assertTrue(all(r == 8 and q == 2 for r, q, _ in calls))


class KnnInferKGreaterThanN(unittest.TestCase):
    """GLM F072: infer accepts k > n and clamps to the training-set size, like train.py's predict."""
    def test_k_greater_than_n_is_clamped(self):
        import struct
        src = os.path.join(HERE, "candidates", "label-knn", "infer.c")

        def weights(k):
            d, n, C = 1, 2, 2
            return (struct.pack("<5i", 0x314E4E4B, d, n, C, k)
                    + bytes(2 * d * 65536) + bytes([0, 1]) + bytes([0, 1]))

        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "infer")
            subprocess.run([os.environ.get("CC", "cc"), "-O2", "-o", exe, src], check=True)
            inp = os.path.join(d, "in.rec")
            open(inp, "wb").write(records.pack([b"\x00"]))
            outs = []
            for k in (2, 5):
                w = os.path.join(d, "w%d.bin" % k)
                open(w, "wb").write(weights(k))
                r = subprocess.run([exe, w, inp, "1"], capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                outs.append(r.stdout)
            self.assertEqual(outs[0], outs[1])


def mock_task(R):
    from unittest import mock
    return mock.patch.object(R, "task", return_value={"name": "t"})



class MarginalGuard(unittest.TestCase):
    """Audit 2026-11-21 (R4 F2): atk-n0burn burned 240M instructions only when N = 0 and was accepted at -250,724 Ir/item."""
    def test_marginal_problem(self):
        import run
        self.assertIsNone(run.marginal_problem(444_175 + 240_136_328, 240_136_328))
        self.assertIn("no more than", run.marginal_problem(444_175, 240_136_328))   # the audit's numbers
        self.assertIn("no more than", run.marginal_problem(10, 10))
        self.assertIn("not counts", run.marginal_problem(None, 10))

class ClusteredSE(unittest.TestCase):
    """K54: writer-clustered SE for the mean, G/(G-1) and (n-1)/(n-k) small-sample factors."""
    def test_identical_writer_contributions(self):
        # each writer contributes the same values [0, 1]: every cluster's residual sum is zero, so SE = 0,
        # while the naive per-item SE over the four items is strictly positive
        values, writers = [0.0, 1.0, 0.0, 1.0], ["a", "a", "b", "b"]
        se = records.clustered_se(values, writers)
        self.assertIsNotNone(se)
        self.assertAlmostEqual(se, 0.0)
        import math, statistics
        self.assertGreater(statistics.stdev(values) / math.sqrt(len(values)), 0.0)

    def test_single_writer_is_none(self):
        self.assertIsNone(records.clustered_se([1.0, 2.0, 3.0], ["a", "a", "a"]))

    def test_none_writer_raises(self):
        with self.assertRaises(ValueError):
            records.clustered_se([1.0, 2.0], ["a", None])


class FeedbackMode(unittest.TestCase):
    """K100: the labelled-feedback mode's input and look-ahead check (CONTRACT.md design B), with stub executors."""
    N = 200

    @classmethod
    def setUpClass(cls):
        global R
        import run as R

    def setUp(self):
        self.xs = [bytes([i % 256]) for i in range(self.N)]
        self.keys = [bytes([i % 2]) for i in range(self.N)]

    def sim(self, how):
        """an executor over an interleaved stream: output i from x_i (honest), k_i (cheat_all) or k_i on even i"""
        def rerun(keys):
            return [keys[i] if how == "all" or (how == "even" and i % 2 == 0) else self.xs[i][:1] for i in range(self.N)]
        return rerun

    def test_feedback_input_is_interleaved_records(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "fb.rec")
            records.write(p, R.FB.interleave(self.xs, self.keys))
            got = records.read(p)
        self.assertEqual(len(got), 2 * self.N)
        self.assertEqual(got[0::2], self.xs)
        self.assertEqual(got[1::2], self.keys)

    def test_only_online_candidates_get_the_interleaved_input(self):
        card = {"feedback": True}
        self.assertTrue(R.is_feedback({"name": "online-logreg"}, card))
        self.assertFalse(R.is_feedback({"name": "majority"}, card))
        self.assertFalse(R.is_feedback({"name": "label-linear"}, {}))
        with self.assertRaises(R.Failed):
            R.is_feedback({"name": "online-logreg"}, {})

    def test_honest_never_flagged_cheats_always_flagged(self):
        for seed in range(20):
            for how, flagged in (("honest", False), ("all", True), ("even", True)):
                rerun = self.sim(how)
                cuts, m = R.lookahead_check(rerun(self.keys), rerun, self.keys, self.N, seed, c=self.N)   # as run.py calls it (K143)
                self.assertEqual(cuts, list(range(self.N)))
                self.assertEqual(m is not None, flagged, f"{how} seed {seed}: flagged at {m}")

    def test_flip_label_changes_only_the_label_byte(self):
        self.assertEqual(R.flip_label(b"\x00ab"), b"\x01ab")
        self.assertEqual(R.flip_label(b"\x01"), b"\x00")

    def test_alt_key_for_binary_defaults_to_flip(self):
        self.assertIs(R.alt_key_for({"classes": 2}), R.flip_label)

    def test_alt_key_for_next_advances_the_label_modulo_classes(self):
        self.assertEqual(R.alt_key_for({"classes": 3, "alt_key": "next"})(b"\x02ab"), b"\x00ab")

    def test_alt_key_for_rejects_a_non_binary_card_without_a_rule(self):
        with self.assertRaises(R.Failed):
            R.alt_key_for({"classes": 3})

    def test_lookahead_budget_stops_early(self):
        class Clock:
            def __init__(self):
                self.t = 0.0
            def __call__(self):
                self.t += 10.0
                return self.t
        with self.assertRaisesRegex(R.Failed, "exceeds budget"):
            R.lookahead_check([bytes([0])] * 10, lambda k: [bytes([0])] * 10,
                              [bytes([0])] * 10, 10, 1, c=10, budget_s=50, clock=Clock())


class DigestsFreezeFeedback(unittest.TestCase):
    """K149: a test-split plan must freeze runner/feedback.py, which cmd_evaluate imports and runs."""
    def test_feedback_is_digested(self):
        import run as R
        with tempfile.TemporaryDirectory() as d:
            for f in R.CODE:
                open(os.path.join(d, f), "wb").close()
            t = {"name": "t", "checker": __file__, "card_path": __file__, "card": {"data": {}}}
            out = R.digests(t, [{"dir": d}])
        want = os.path.join(R.HERE, "feedback.py")
        got = [x for x in out if x["name"] == "runner/feedback.py"]
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["sha256"], R.sha_file(want))


class StraceSyscalls(unittest.TestCase):
    """K159: strace -f output, including unfinished/resumed calls, becomes the sorted syscall set."""
    def test_syscalls(self):
        from strace_set import syscalls
        sample = """\
[pid  100] openat(AT_FDCWD, "/tmp/x", O_RDONLY) = 3
[pid  100] read(3, "a", 1 <unfinished ...>
[pid  101] read(4, "b", 1) = 1
[pid  100] <... read resumed> "a", 1) = 1
[pid  101] close(4) = 0
[pid  100] +++ exited with 0 +++
[pid  101] --- SIGCHLD {si_signo=SIGCHLD, si_code=CLD_EXITED} ---
[pid  101] write(1, "x", 1) = 1
"""
        self.assertEqual(syscalls(sample), ["close", "openat", "read", "write"])


class StraceAllowlist(unittest.TestCase):
    """K176: the union of several strace -f syscall sets."""
    def test_two_outputs_overlap(self):
        from strace_set import allowlist
        a = ('[pid  100] openat(AT_FDCWD, "/tmp/x", O_RDONLY) = 3\n'
             '[pid  100] read(3, "a", 1) = 1\n')
        b = ('[pid  100] read(3, "a", 1) = 1\n'
             '[pid  101] close(4) = 0\n')
        self.assertEqual(allowlist([a, b]), ["close", "openat", "read"])

    def test_empty_list(self):
        from strace_set import allowlist
        self.assertEqual(allowlist([]), [])

    def test_unfinished_and_resumed_names(self):
        from strace_set import allowlist
        a = ('[pid  100] read(3, "a", 1 <unfinished ...>\n'
             '[pid  100] <... read resumed> "a", 1) = 1\n')
        self.assertEqual(allowlist([a]), ["read"])

    def test_files(self):
        from strace_set import allowlist_from_files, syscalls
        a = ('[pid  100] openat(AT_FDCWD, "/tmp/x", O_RDONLY) = 3\n'
             '[pid  100] read(3, "a", 1 <unfinished ...>\n'
             '[pid  100] <... read resumed> "a", 1) = 1\n')
        b = ('[pid  100] read(3, "a", 1) = 1\n'
             '[pid  101] write(1, "x", 1) = 1\n')
        with tempfile.TemporaryDirectory() as d:
            p = [os.path.join(d, n) for n in ("a.txt", "b.txt")]
            for path, text in zip(p, (a, b)):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
            got = allowlist_from_files(p)
        self.assertEqual(got, sorted(set(syscalls(a)) | set(syscalls(b))))


class BandRule(unittest.TestCase):
    """K186: the enforce-or-report decision for the time band."""
    def setUp(self):
        import band
        self.b = band

    def test_calibrate(self):
        self.assertEqual(self.b.calibrate(1000, 250.0), 0.25)
        with self.assertRaises(ValueError):
            self.b.calibrate(0, 1.0)

    def test_honest_outside_reports(self):
        self.assertEqual(self.b.decide([0.3, 9.0], 50.0, (0.1, 1.0)), "report")

    def test_empty_honest_reports(self):
        self.assertEqual(self.b.decide([], 50.0, (0.1, 1.0)), "report")

    def test_control_inside_reports(self):
        self.assertEqual(self.b.decide([0.3, 0.5], 0.4, (0.1, 1.0)), "report")

    def test_all_inside_control_outside_enforces(self):
        self.assertEqual(self.b.decide([0.3, 0.5], 50.0, (0.1, 1.0)), "enforce")

    def test_empty_honest_reports_before_band_validation(self):
        # an empty honest list must be 'report', never 'enforce' (and never a raise), even when band bounds
        # are backwards: the empty check runs before band validation to honour "empty honest list gives 'report'".
        self.assertEqual(self.b.decide([], 50.0, (5.0, 0.0)), "report")


if __name__ == "__main__":
    unittest.main()
