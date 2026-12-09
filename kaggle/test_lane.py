"""Known-answer tests for kaggle/lane.py (no network, no Kaggle account; the kaggle CLI is stubbed)."""
import base64, json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lane as K  # noqa: E402

PUSH_OK = "Kernel version 3 successfully pushed.  Please check progress at https://www.kaggle.com/code/u/forge-hello"


def done(stdout="", rc=0, stderr=""):
    return subprocess.CompletedProcess([], rc, stdout, stderr)


class Status(unittest.TestCase):
    def test_enum_names_map_exactly(self):   # kaggle 2.2.5: '<id> has status "KernelWorkerStatus.<NAME>"'
        s = lambda n: f'u/forge-x has status "KernelWorkerStatus.{n}"'
        self.assertEqual(K.state(s("COMPLETE")), K.DONE)
        for n in ("ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"):
            self.assertEqual(K.state(s(n)), K.FAILED)
        for n in ("QUEUED", "RUNNING", "NEW_SCRIPT"):
            self.assertEqual(K.state(s(n)), K.WAITING)
        self.assertEqual(K.state('u/forge-x has status "complete"'), K.UNKNOWN)   # lower case is not the enum

    def test_kernel_id_and_api_errors_do_not_decide(self):   # review of PR #420, finding 1
        self.assertEqual(K.state('alice/forge-complete-x has status "KernelWorkerStatus.RUNNING"'), K.WAITING)
        for noise in ("503 Server Error: Service Unavailable", "ConnectionError: reset", "429 Client Error", ""):
            self.assertEqual(K.state(noise), K.UNKNOWN)

    def test_push_success_needs_the_success_line(self):   # 2.2.5 prints 'Kernel push error' and exits 0
        self.assertTrue(K.pushed(PUSH_OK))
        self.assertFalse(K.pushed("Kernel push error: Notebook not found"))
        self.assertFalse(K.pushed(""))


class Build(unittest.TestCase):
    def test_slug_rejects_unsafe_job_names(self):
        self.assertEqual(K.slug("prover_timing"), "forge-prover-timing")
        for bad in ("../x", "A", "a b", "", "x" * 50):
            with self.assertRaises(SystemExit):
                K.slug(bad)

    def test_build_embeds_input_and_writes_gpu_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            inp = Path(d, "in.json")
            inp.write_text(json.dumps({"statements": [["t1", "theorem t1 : True := by\n  sorry\n"]], "max_new_tokens": 16}))
            meta = K.build("prover_timing", os.path.join(d, "k"), "someone", "NvidiaTeslaT4", str(inp))
            code = Path(d, "k", "script.py").read_text()
            self.assertNotIn(K.PLACEHOLDER, code)
            self.assertIn(base64.b64encode(inp.read_bytes()).decode(), code)
            compile(code, "script.py", "exec")
            self.assertEqual(json.loads(Path(d, "k", "kernel-metadata.json").read_text()), meta)
            self.assertEqual(meta["id"], "someone/forge-prover-timing")
            self.assertTrue(meta["is_private"] and meta["enable_gpu"] and meta["enable_internet"])
            self.assertEqual(meta["machine_shape"], "NvidiaTeslaT4")

    def test_prover_batch_reuses_the_timing_script(self):   # script.py is a link: one script, two inputs
        with tempfile.TemporaryDirectory() as d:
            inp = Path(d, "in.json"); inp.write_text(json.dumps({"statements": [], "max_new_tokens": 8,
                                                                 "transformers_n": 0}))
            meta = K.build("prover_batch", os.path.join(d, "k"), "u", "NvidiaTeslaT4", str(inp))
            code = Path(d, "k", "script.py").read_text()
        self.assertEqual(meta["id"], "u/forge-prover-batch")   # its own kernel: never replaces a prover_timing run
        compile(code, "script.py", "exec")
        self.assertIn('INPUT.get("transformers_n"', code)
        self.assertIn("max_time=left", code)   # every baseline attempt is capped by the job's budget

    def test_accelerator_none_is_a_cpu_kernel(self):
        with tempfile.TemporaryDirectory() as d:
            meta = K.build("hello", os.path.join(d, "k"), "u", "none")
            self.assertFalse(meta["enable_gpu"])
            self.assertNotIn("machine_shape", meta)

    def test_build_refuses_input_that_is_not_json(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "in.json").write_text("not json")
            with self.assertRaises(ValueError):
                K.build("prover_timing", os.path.join(d, "k"), "u", "NvidiaTeslaT4", os.path.join(d, "in.json"))


class Main(unittest.TestCase):
    def run_main(self, replies, extra=()):
        """Run lane.main with the kaggle CLI replaced by `replies`: {'push': r, 'status': [r, ...], 'output': r}."""
        calls, statuses = [], list(replies.get("status", []))

        def fake(*args, timeout=120):
            calls.append(args[1])
            if args[1] == "status":
                return statuses.pop(0) if statuses else done("still nothing")
            if args[1] == "output":
                for name in replies.get("files", []):
                    Path(args[args.index("-p") + 1], name).write_text("{}")
                return replies.get("output", done())
            return replies["push"]

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}), \
                mock.patch.object(K, "kaggle", fake), mock.patch.object(K.time, "sleep", lambda s: None):
            rc = K.main(["hello", d, "--accelerator", "none", *extra])
            rec = json.loads(Path(d, "run.json").read_text())
        return rc, rec, calls

    def test_push_error_stops_without_polling(self):   # review finding 2: it used to poll for 150 minutes
        rc, rec, calls = self.run_main({"push": done("Kernel push error: bad metadata")})
        # tried as a token, then legacy; never polled
        self.assertEqual((rc, rec["state"], calls), (2, "push_failed", ["push", "push"]))

    def test_complete_with_output_is_success(self):
        rc, rec, _ = self.run_main({"push": done(PUSH_OK), "status": [
            done('u/forge-hello has status "KernelWorkerStatus.RUNNING"'),
            done('u/forge-hello has status "KernelWorkerStatus.COMPLETE"')], "files": ["hello.json"]})
        self.assertEqual((rc, rec["state"], rec["output_files"]), (0, "complete", ["hello.json"]))

    def test_complete_without_output_is_a_failure(self):   # review finding 8
        rc, rec, _ = self.run_main({"push": done(PUSH_OK),
                                    "status": [done('u/forge-hello has status "KernelWorkerStatus.COMPLETE"')]})
        self.assertEqual((rc, rec["state"]), (2, "complete"))

    def test_api_blip_keeps_polling_then_completes(self):
        rc, rec, _ = self.run_main({"push": done(PUSH_OK), "status": [
            done("", 1, "503 Server Error"), done('u/forge-hello has status "KernelWorkerStatus.COMPLETE"')],
            "files": ["hello.json"]})
        self.assertEqual(rc, 0)

    def test_unreadable_status_gives_up_after_the_limit(self):
        rc, rec, calls = self.run_main({"push": done(PUSH_OK), "status": []})   # every poll unparseable
        self.assertEqual((rc, rec["state"], calls.count("status")), (3, "gave_up_unknown", K.MAX_UNKNOWN))

    # --fetch (run 48241052520 gave up with the kernel still RUNNING): never pushes, polls the existing kernel
    def test_fetch_of_a_finished_kernel_pushes_nothing_and_downloads(self):
        rc, rec, calls = self.run_main({"status": [done('u/forge-hello has status "KernelWorkerStatus.COMPLETE"')],
                                        "files": ["timing.json"]}, ["--fetch"])
        self.assertEqual((rc, rec["state"], calls, rec["output_files"]),
                         (0, "complete", ["status", "output"], ["timing.json"]))

    def test_fetch_waits_for_a_running_kernel(self):
        rc, rec, calls = self.run_main({"status": [done('u/forge-hello has status "KernelWorkerStatus.RUNNING"'),
                                                   done('u/forge-hello has status "KernelWorkerStatus.COMPLETE"')],
                                        "files": ["timing.json"]}, ["--fetch"])
        self.assertEqual((rc, calls), (0, ["status", "status", "output"]))

    def test_fetch_of_an_errored_kernel_still_gets_its_logs(self):
        rc, rec, calls = self.run_main({"status": [done('u/forge-hello has status "KernelWorkerStatus.ERROR"')],
                                        "files": ["timing.json"]}, ["--fetch"])
        self.assertEqual((rc, rec["state"], calls[-1]), (2, "failed", "output"))

    def test_fetch_with_an_unreadable_status_stops_on_both_credentials(self):
        rc, rec, calls = self.run_main({"status": [done("", 1, "401 Unauthorized"), done("", 1, "401")]}, ["--fetch"])
        self.assertEqual((rc, rec["state"], calls), (2, "status_failed", ["status", "status"]))

    def test_fetch_falls_back_to_legacy_when_the_token_is_refused(self):
        rc, rec, calls = self.run_main({"status": [done("", 1, "401 Unauthorized"),
                                                   done('u/forge-hello has status "KernelWorkerStatus.COMPLETE"')],
                                        "files": ["timing.json"]}, ["--fetch"])
        self.assertEqual((rc, rec["auth"], calls), (0, "legacy", ["status", "status", "output"]))

    def test_fetch_keeps_polling_an_unreadable_first_status(self):   # review: UNKNOWN never ends a run early
        rc, rec, calls = self.run_main({"status": [done("503 Server Error"),
                                                   done('u/forge-hello has status "KernelWorkerStatus.COMPLETE"')],
                                        "files": ["timing.json"]}, ["--fetch"])
        self.assertEqual((rc, calls, "first_status" in rec["fetch"]), (0, ["status", "status", "output"], True))

    def test_hung_cli_call_is_a_result_not_a_crash(self):   # review finding 8: TimeoutExpired
        with mock.patch.object(K.subprocess, "run", side_effect=subprocess.TimeoutExpired("kaggle", 1)):
            r = K.kaggle("kernels", "status", "u/x", timeout=1)
        self.assertEqual(r.returncode, 124)

    def test_token_alone_is_enough_and_no_credential_is_refused(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "u"}, clear=True):
            self.assertEqual(K.main(["hello", d, "--accelerator", "none"]), 1)   # no token, no key: refused early
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "u", "KAGGLE_API_TOKEN": "t"}, clear=True), \
                mock.patch.object(K, "kaggle", lambda *a, **k: done("Kernel push error: x")):
            self.assertEqual(K.main(["hello", d, "--accelerator", "none"]), 2)   # got past the credential check

    def test_key_secret_is_tried_as_token_first_then_legacy(self):   # run 48213413191: key refused on the legacy path
        envs = K.auth_envs({"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "abc"})
        self.assertEqual([m for m, _ in envs], ["key-as-token", "legacy"])
        self.assertEqual(envs[0][1]["KAGGLE_API_TOKEN"], "abc")
        self.assertNotIn("KAGGLE_API_TOKEN", envs[1][1])
        self.assertEqual([m for m, _ in K.auth_envs({"KAGGLE_API_TOKEN": "t", "KAGGLE_KEY": "k"})], ["token", "legacy"])
        self.assertEqual([m for m, _ in K.auth_envs({"KAGGLE_API_TOKEN": "t"})], ["token"])

    def test_falls_back_to_legacy_only_on_an_auth_refusal(self):
        seen = []

        def fake(*a, timeout=120):
            seen.append(K.ENV.get("KAGGLE_API_TOKEN"))
            return done("Authentication required to call the Kaggle API." if K.ENV.get("KAGGLE_API_TOKEN") else PUSH_OK)

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}, clear=True), \
                mock.patch.object(K, "kaggle", fake), mock.patch.object(K.time, "sleep", lambda s: None):
            K.main(["hello", d, "--accelerator", "none", "--wait", "0"])
            rec = json.loads(Path(d, "run.json").read_text())
        self.assertEqual(seen[:2], ["k", None])   # token path first, then legacy
        self.assertEqual((rec["auth_tried"], rec["auth"]), (["key-as-token", "legacy"], "legacy"))

    def test_a_traceback_on_the_token_path_still_falls_back(self):
        def fake(*a, timeout=120):
            if K.ENV.get("KAGGLE_API_TOKEN"):
                return done("", 1, "Traceback ...\nrequests.exceptions.HTTPError: 401 Client Error: Unauthorized")
            return done("Kernel push error: Notebook not found")   # legacy accepted, push itself refused

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}, clear=True), \
                mock.patch.object(K, "kaggle", fake):
            self.assertEqual(K.main(["hello", d, "--accelerator", "none"]), 2)
            rec = json.loads(Path(d, "run.json").read_text())
        self.assertEqual((rec["auth_tried"], rec["state"]), (["key-as-token", "legacy"], "push_failed"))
        self.assertIn("Notebook not found", rec["push"])   # the last attempt's output is the one recorded

    def test_shape_never_reveals_the_value(self):
        secret = "0123456789abcdef0123456789abcdef"
        self.assertEqual(K.shape(secret), "legacy-like (32 hex), 32 chars")
        self.assertNotIn(secret, K.shape(secret))
        self.assertEqual(K.shape("KGAT_xyz"), "token-like, 8 chars")
        self.assertEqual(K.shape(None), "empty")

    def test_long_push_output_keeps_its_first_line(self):   # run 48179564134 kept only the tail of the auth help
        long = "Authentication required to call the Kaggle API.\n" + "x" * 3000
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}, clear=True), \
                mock.patch.object(K, "kaggle", lambda *a, **k: done(long)):
            K.main(["hello", d, "--accelerator", "none"])
            self.assertTrue(json.loads(Path(d, "run.json").read_text())["push"].startswith("Authentication required"))

    def test_dry_run_spends_nothing_and_needs_no_key(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            calls = []
            with mock.patch.object(K, "kaggle", lambda *a, **k: calls.append(a)):
                self.assertEqual(K.main(["hello", d, "--accelerator", "none", "--dry"]), 0)
            self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
