"""Known-answer tests for kaggle/run.py (no network, no Kaggle account)."""
import base64, json, os, sys, tempfile, unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as K  # noqa: E402


class KaggleRun(unittest.TestCase):
    def test_state_maps_status_text(self):
        self.assertEqual(K.state('owner/forge-x has status "KernelWorkerStatus.COMPLETE"'), K.DONE)
        self.assertEqual(K.state('owner/forge-x has status "error"'), K.FAILED)
        self.assertEqual(K.state('owner/forge-x has status "CANCEL_ACKNOWLEDGED"'), K.FAILED)
        self.assertEqual(K.state('owner/forge-x has status "running"'), K.WAITING)
        self.assertEqual(K.state("some reworded message"), K.WAITING)   # unknown never ends a run early

    def test_slug_rejects_unsafe_job_names(self):
        self.assertEqual(K.slug("prover_timing"), "forge-prover-timing")
        for bad in ("../x", "A", "a b", "", "x" * 50):
            with self.assertRaises(SystemExit):
                K.slug(bad)

    def test_build_embeds_input_and_writes_gpu_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            inp = Path(d, "in.json")
            data = {"statements": [["t1", "theorem t1 : True := by\n  sorry\n"]], "max_new_tokens": 16}
            inp.write_text(json.dumps(data))
            meta = K.build("prover_timing", os.path.join(d, "k"), "someone", "NvidiaTeslaT4", str(inp))
            code = Path(d, "k", "script.py").read_text()
            self.assertNotIn(K.PLACEHOLDER, code)
            self.assertIn(base64.b64encode(inp.read_bytes()).decode(), code)
            compile(code, "script.py", "exec")
            on_disk = json.loads(Path(d, "k", "kernel-metadata.json").read_text())
            self.assertEqual(on_disk, meta)
            self.assertEqual(meta["id"], "someone/forge-prover-timing")
            self.assertTrue(meta["is_private"] and meta["enable_gpu"] and meta["enable_internet"])
            self.assertEqual(meta["machine_shape"], "NvidiaTeslaT4")

    def test_build_refuses_input_that_is_not_json(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "in.json").write_text("not json")
            with self.assertRaises(ValueError):
                K.build("prover_timing", os.path.join(d, "k"), "u", "NvidiaTeslaT4", os.path.join(d, "in.json"))

    def test_dry_run_spends_nothing_and_needs_no_key(self):
        env = {k: os.environ.pop(k) for k in ("KAGGLE_USERNAME", "KAGGLE_KEY") if k in os.environ}
        try:
            with tempfile.TemporaryDirectory() as d:
                Path(d, "in.json").write_text(json.dumps({"statements": [], "max_new_tokens": 1}))
                calls = []
                real = K.kaggle
                K.kaggle = lambda *a, **k: calls.append(a)
                try:
                    self.assertEqual(K.main(["prover_timing", d, "--input", os.path.join(d, "in.json"), "--dry"]), 0)
                finally:
                    K.kaggle = real
                self.assertEqual(calls, [])
        finally:
            os.environ.update(env)


if __name__ == "__main__":
    unittest.main()
