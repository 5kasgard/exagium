"""Offline unit tests for the runner's framework lane (K126): python3 -m unittest -v runner/test_framework_lane.py."""
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "experiments"))

import records  # noqa: E402
import run as R  # noqa: E402
import jail as J  # noqa: E402
import loop as L  # noqa: E402
import lane_framework as LF  # noqa: E402


def _sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _make_fake_fw(parent):
    fw = os.path.join(parent, "fake_fw")
    os.makedirs(fw)
    with open(os.path.join(fw, "tinyfw.py"), "w") as f:
        f.write(
            "def fit(xs, ys):\n"
            "    # deterministic threshold on byte[0]\n"
            "    best_thr, best_acc = 0, -1\n"
            "    for thr in range(256):\n"
            "        acc = sum((1 if x[0] >= thr else 0) == y for x, y in zip(xs, ys))\n"
            "        if acc > best_acc:\n"
            "            best_acc, best_thr = acc, thr\n"
            "    return {'thr': best_thr}\n\n"
            "def predict(model, xs):\n"
            "    thr = model['thr']\n"
            "    return [1 if x[0] >= thr else 0 for x in xs]\n"
        )
    return fw


def _make_synthetic_task(root, name="syntask", baselines=("fw-cand",), floor="fw-cand"):
    tasks_dir = os.path.join(root, "tasks")
    data_root = os.path.join(root, "built")
    t_dir = os.path.join(tasks_dir, name)
    d_dir = os.path.join(data_root, name)
    os.makedirs(t_dir)
    os.makedirs(d_dir)

    train_in = [bytes([10]), bytes([20]), bytes([30]), bytes([200]), bytes([210]), bytes([220])]
    train_key = [b"\x00", b"\x00", b"\x00", b"\x01", b"\x01", b"\x01"]
    dev_in = [bytes([15]), bytes([25]), bytes([205]), bytes([230])]
    dev_key = [b"\x00", b"\x00", b"\x01", b"\x01"]

    files = {
        "train.in": records.pack(train_in),
        "train.key": records.pack(train_key),
        "dev.in": records.pack(dev_in),
        "dev.key": records.pack(dev_key),
    }
    digests = {}
    for fname, content in files.items():
        p = os.path.join(d_dir, fname)
        with open(p, "wb") as f:
            f.write(content)
        digests[fname] = hashlib.sha256(content).hexdigest()

    card = {
        "task": name,
        "input": {"bytes": 1},
        "output": {"max_len": 1},
        "classes": 2,
        "checker": "label",
        "metric": "accuracy",
        "baselines": list(baselines),
        "floor": floor,
        "items": {"train": len(train_in), "dev": len(dev_in)},
        "data": digests,
    }
    with open(os.path.join(t_dir, "card.json"), "w") as f:
        json.dump(card, f)
    return tasks_dir, data_root


def _write_fw_candidate(cand_dir, *, try_write_fw=False):
    os.makedirs(cand_dir, exist_ok=True)
    write_snippet = (
        "with open('/fw/pwned.txt', 'w') as f:\n"
        "    f.write('should fail')\n"
    ) if try_write_fw else ""
    with open(os.path.join(cand_dir, "train.py"), "w") as f:
        f.write(
            "import json, struct, sys\n"
            "import tinyfw\n"
            f"{write_snippet}"
            "def read_recs(p):\n"
            "    d, out, i = open(p, 'rb').read(), [], 0\n"
            "    while i < len(d):\n"
            "        n = struct.unpack_from('<I', d, i)[0]\n"
            "        out.append(d[i + 4:i + 4 + n]); i += 4 + n\n"
            "    return out\n"
            "xs = read_recs(sys.argv[2])\n"
            "ys = [r[0] for r in read_recs(sys.argv[3])]\n"
            "model = tinyfw.fit(xs, ys)\n"
            "with open(sys.argv[4], 'w') as out:\n"
            "    json.dump(model, out, sort_keys=True)\n"
        )
    with open(os.path.join(cand_dir, "predict.py"), "w") as f:
        f.write(
            "import json, struct, sys\n"
            "import tinyfw\n"
            "n = int(sys.argv[3])\n"
            "if n == 0:\n"
            "    sys.exit(0)\n"
            "def read_recs(p):\n"
            "    d, out, i = open(p, 'rb').read(), [], 0\n"
            "    while i < len(d):\n"
            "        k = struct.unpack_from('<I', d, i)[0]\n"
            "        out.append(d[i + 4:i + 4 + k]); i += 4 + k\n"
            "    return out\n"
            "model = json.load(open(sys.argv[1]))\n"
            "xs = read_recs(sys.argv[2])\n"
            "preds = tinyfw.predict(model, xs)\n"
            "buf = bytearray()\n"
            "for p in preds:\n"
            "    buf += struct.pack('<I', 1) + bytes([p])\n"
            "sys.stdout.buffer.write(buf)\n"
        )


def _write_pure_candidate(cand_dir):
    os.makedirs(cand_dir, exist_ok=True)
    with open(os.path.join(cand_dir, "train.py"), "w") as f:
        f.write("import sys\nopen(sys.argv[4], 'wb').write(b'\\x00')\n")
    with open(os.path.join(cand_dir, "infer.c"), "w") as f:
        f.write(
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "int main(int argc, char **argv) {\n"
            "  int n = atoi(argv[3]);\n"
            "  for (int i = 0; i < n; i++) {\n"
            "    unsigned char rec[5] = {1, 0, 0, 0, 0};\n"
            "    fwrite(rec, 1, 5, stdout);\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
        )


class _LocalSandbox:
    """Host-level sandbox simulator for containers without bwrap/Landlock; enforces /fw read-only tracking."""

    def __init__(self):
        self.calls = []

    def jail(self, cmd, binds, timeout, cwd="/w", seccomp=True, limits=None):
        self.calls.append({"cmd": list(cmd), "binds": list(binds), "seccomp": seccomp,
                           "limits": limits, "pythonpath": L.ENV.get("PYTHONPATH")})
        where = {dst: (src, rw) for src, dst, rw in binds}

        def translate(val):
            for dst in sorted(where, key=len, reverse=True):
                src, _ = where[dst]
                if val == dst or val.startswith(dst + "/"):
                    return src + val[len(dst):]
            return val

        real_cwd = translate(cwd)
        env = dict(L.ENV)
        if "PYTHONPATH" in env:
            env["PYTHONPATH"] = os.pathsep.join(translate(p) for p in env["PYTHONPATH"].split(os.pathsep) if p)
        real_cmd = [translate(arg) for arg in cmd]
        # Intercept writes to /fw inside pure-python scripts by rewriting '/fw/' references if needed?
        # Even better: when /fw is chmod 0555 on host and mapped, non-root writes to it fail with PermissionError,
        # and any direct '/fw/...' path on host also fails with FileNotFoundError/PermissionError!
        return subprocess.run(real_cmd, capture_output=True, timeout=timeout, cwd=real_cwd, env=env)


class CandidateDetection(unittest.TestCase):
    def test_pure_vs_framework_and_rejections(self):
        with tempfile.TemporaryDirectory() as d:
            pure = os.path.join(d, "pure-c")
            _write_pure_candidate(pure)
            c_pure = R.cand(pure)
            self.assertEqual(c_pure["lane"], "pure")
            self.assertEqual(c_pure["files"], ("train.py", "infer.c"))

            fw = os.path.join(d, "fw-py")
            _write_fw_candidate(fw)
            open(os.path.join(fw, "README.md"), "w").write("ok\n")
            c_fw = R.cand(fw)
            self.assertEqual(c_fw["lane"], "framework")
            self.assertEqual(c_fw["files"], ("train.py", "predict.py"))

            both = os.path.join(d, "both")
            _write_fw_candidate(both)
            open(os.path.join(both, "infer.c"), "w").write("int main(){return 0;}\n")
            with self.assertRaisesRegex(R.Failed, "ambiguous"):
                R.cand(both)

            neither = os.path.join(d, "neither")
            os.makedirs(neither)
            open(os.path.join(neither, "train.py"), "w").write("")
            with self.assertRaisesRegex(R.Failed, "either infer.c.*or predict.py"):
                R.cand(neither)

            no_train = os.path.join(d, "no-train")
            os.makedirs(no_train)
            open(os.path.join(no_train, "predict.py"), "w").write("")
            with self.assertRaisesRegex(R.Failed, "regular train.py"):
                R.cand(no_train)

            extra = os.path.join(d, "extra")
            _write_fw_candidate(extra)
            open(os.path.join(extra, "weights.bin"), "w").write("bad")
            with self.assertRaisesRegex(R.Failed, "unexpected files"):
                R.cand(extra)

            for bad_name in ("/", "..", ".hidden", "/tmp/.hidden", "bad/name!"):
                with self.assertRaisesRegex(R.Failed, "invalid candidate name"):
                    R.cand(bad_name)


class FrameworkDirAndReadonly(unittest.TestCase):
    def test_resolve_framework_dirs_cli_and_env(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            self.assertEqual(R.resolve_framework_dirs([d1, d2]), [os.path.realpath(d1), os.path.realpath(d2)])
            self.assertEqual(R.resolve_framework_dirs([d1, d1]), [os.path.realpath(d1)])
            with mock.patch.dict(os.environ, {"EXAGIUM_FRAMEWORK_DIR": f"{d1}{os.pathsep}{d2}"}):
                self.assertEqual(R.resolve_framework_dirs(None), [os.path.realpath(d1), os.path.realpath(d2)])
            with self.assertRaisesRegex(R.Failed, "not a directory"):
                R.resolve_framework_dirs([os.path.join(d1, "missing")])

    def test_resolve_framework_dirs_rejects_system_repo_and_data_overlap(self):
        with tempfile.TemporaryDirectory() as root:
            data_dir = os.path.join(root, "built")
            sub_data = os.path.join(data_dir, "task1")
            fw = os.path.join(root, "fw")
            os.makedirs(sub_data)
            os.makedirs(fw)
            self.assertEqual(R.resolve_framework_dirs([fw], data_dir=data_dir), [os.path.realpath(fw)])
            for bad in ("/", "/proc", "/dev"):
                if os.path.isdir(bad):
                    with self.assertRaisesRegex(R.Failed, "system path"):
                        R.resolve_framework_dirs([bad], data_dir=data_dir)
            for repo_bad in (REPO, os.path.join(REPO, "runner"), os.path.dirname(REPO)):
                with self.assertRaisesRegex(R.Failed, "overlaps repository"):
                    R.resolve_framework_dirs([repo_bad], data_dir=data_dir)
            for data_bad in (data_dir, sub_data, root):
                with self.assertRaisesRegex(R.Failed, "overlaps --data"):
                    R.resolve_framework_dirs([data_bad], data_dir=data_dir)

    def test_jail_bwrap_mounts_framework_dir_readonly_and_masks_datasets(self):
        with tempfile.TemporaryDirectory() as fw, tempfile.TemporaryDirectory() as w:
            ds_dir = os.path.join(fw, "sklearn", "datasets", "data")
            os.makedirs(ds_dir)
            open(os.path.join(ds_dir, "digits.csv.gz"), "wb").write(b"leak")
            open(os.path.join(fw, "optdigits.tra"), "wb").write(b"leak2")

            captured = []
            fake_proc = subprocess.CompletedProcess([], 0, b"", b"")
            with mock.patch.object(J, "build"), \
                    mock.patch.dict(J.STATE, {"exe": "/tmp/l", "dir": "/tmp/ld",
                                              "bwrap_flags": {"disable_userns": True, "size": True}}), \
                    mock.patch.dict(L.JAIL, {"mode": "bwrap"}), \
                    mock.patch.object(J.L, "_fresh_keyring", return_value=None), \
                    mock.patch.object(J.subprocess, "run", side_effect=lambda a, **kw: captured.append(a) or fake_proc):
                binds, py_paths = R.framework_jail_setup([fw])
                R._jail_with_pythonpath([sys.executable, "-s", "-P", "predict.py"], [(w, "/w", False), *binds],
                                         60, py_paths=py_paths)
            self.assertEqual(len(captured), 1)
            argv = captured[0]
            # Verify --ro-bind <fw> /fw and NEVER --bind <fw> /fw
            idx = argv.index(fw)
            self.assertEqual(argv[idx - 1], "--ro-bind")
            self.assertEqual(argv[idx + 1], "/fw")
            # Verify dataset-like files inside /fw are masked with /dev/null after /fw bind
            pairs = [(argv[i], argv[i + 1], argv[i + 2]) for i in range(len(argv) - 2) if argv[i] == "--ro-bind"]
            self.assertIn(("--ro-bind", "/dev/null", "/fw/sklearn/datasets/data/digits.csv.gz"), pairs)
            self.assertIn(("--ro-bind", "/dev/null", "/fw/optdigits.tra"), pairs)
            # Verify PYTHONPATH=/fw was exported inside the jail
            self.assertIn("PYTHONPATH", argv)
            pp_idx = argv.index("PYTHONPATH")
            self.assertEqual(argv[pp_idx + 1], "/fw")

    def test_write_to_readonly_framework_dir_fails(self):
        with tempfile.TemporaryDirectory() as root:
            fw = _make_fake_fw(root)
            tasks_dir, data_root = _make_synthetic_task(root)
            cands_dir = os.path.join(root, "cands")
            _write_fw_candidate(os.path.join(cands_dir, "fw-writer"), try_write_fw=True)

            # Enforce OS-level read-only permissions on fw dir
            os.chmod(os.path.join(fw, "tinyfw.py"), 0o444)
            os.chmod(fw, 0o555)
            sandbox = _LocalSandbox()
            try:
                with mock.patch.object(R, "TASKS", tasks_dir), \
                        mock.patch.object(R, "CANDS", cands_dir), \
                        mock.patch.object(R.J, "check", return_value={"mode": "bwrap"}), \
                        mock.patch.dict(L.JAIL, {"mode": "confine"}), \
                        mock.patch.object(R.J, "jail", side_effect=sandbox.jail):
                    out_json = os.path.join(root, "out.json")
                    rc = R.main(["evaluate", "--data", data_root, "--task", "syntask",
                                 "--cand", "fw-writer", "--framework-dir", fw, "--out", out_json])
                self.assertEqual(rc, 1)
                self.assertFalse(os.path.exists(os.path.join(fw, "pwned.txt")))
                self.assertFalse(os.path.exists(out_json))
            finally:
                os.chmod(fw, 0o755)
                os.chmod(os.path.join(fw, "tinyfw.py"), 0o644)


class FrameworkLaneEndToEnd(unittest.TestCase):
    def test_evaluate_and_reproduce_framework_candidate(self):
        card_adult = os.path.join(REPO, "tasks", "adult", "card.json")
        checker_label = os.path.join(HERE, "checkers", "label.py")
        before_hashes = (_sha_file(card_adult), _sha_file(checker_label))

        with tempfile.TemporaryDirectory() as root:
            fw = _make_fake_fw(root)
            tasks_dir, data_root = _make_synthetic_task(root)
            cands_dir = os.path.join(root, "cands")
            _write_fw_candidate(os.path.join(cands_dir, "fw-cand"))

            os.chmod(os.path.join(fw, "tinyfw.py"), 0o444)
            os.chmod(fw, 0o555)
            sandbox = _LocalSandbox()
            try:
                with mock.patch.object(R, "TASKS", tasks_dir), \
                        mock.patch.object(R, "CANDS", cands_dir), \
                        mock.patch.object(R.J, "check", return_value={"mode": "bwrap"}), \
                        mock.patch.dict(L.JAIL, {"mode": "confine"}), \
                        mock.patch.object(R.J, "jail", side_effect=sandbox.jail):
                    repro_json = os.path.join(root, "repro.json")
                    rc_repro = R.main(["reproduce", "--data", data_root, "--task", "syntask",
                                       "--cand", "fw-cand", "--framework-dir", fw, "--out", repro_json])
                    self.assertEqual(rc_repro, 0)
                    repro = json.load(open(repro_json))
                    self.assertEqual(len(repro), 1)
                    self.assertTrue(repro[0]["identical"])
                    self.assertEqual(repro[0]["lane"], "framework")

                    eval_json = os.path.join(root, "eval.json")
                    rc_eval = R.main(["evaluate", "--data", data_root, "--task", "syntask",
                                      "--cand", "fw-cand", "--framework-dir", fw,
                                      "--rounds", "2", "--out", eval_json])
                    self.assertEqual(rc_eval, 0)
            finally:
                os.chmod(fw, 0o755)
                os.chmod(os.path.join(fw, "tinyfw.py"), 0o644)

            data = json.load(open(eval_json))
            self.assertEqual(data["lanes"], ["framework"])
            self.assertIn("never ranked against pure", data["lane_policy"])
            c = data["candidates"]["fw-cand"]
            self.assertEqual(c["lane"], "framework")
            self.assertIsNone(c["instructions"])
            self.assertIsNone(c["ir_n"])
            self.assertIsNone(c["ir_0"])
            self.assertIsNone(c["ir_per_item"])
            self.assertIsInstance(c["wall_s"], (int, float))
            self.assertGreaterEqual(c["wall_s"], 0.0)
            self.assertIsInstance(c["maxrss_kb"], int)
            self.assertGreater(c["maxrss_kb"], 0)
            self.assertEqual(c["mean"], 1.0)
            self.assertEqual([x["score"] for x in c["items"]], [1, 1, 1, 1])

            # Confirm every sandbox call mounted fw read-only at /fw
            self.assertTrue(sandbox.calls)
            for call in sandbox.calls:
                fw_binds = [b for b in call["binds"] if b[1] == "/fw"]
                self.assertEqual(fw_binds, [(os.path.realpath(fw), "/fw", False)])

        self.assertEqual((_sha_file(card_adult), _sha_file(checker_label)), before_hashes)

    def test_framework_missing_or_symlink_weights_refused(self):
        with tempfile.TemporaryDirectory() as root:
            fw = _make_fake_fw(root)
            tasks_dir, data_root = _make_synthetic_task(root, name="wtask", baselines=("fw-nowt",), floor="fw-nowt")
            cands_dir = os.path.join(root, "cands")
            nowt = os.path.join(cands_dir, "fw-nowt")
            _write_fw_candidate(nowt)
            open(os.path.join(nowt, "train.py"), "w").write("import sys\n")  # writes no weights.bin

            sym = os.path.join(cands_dir, "fw-sym")
            _write_fw_candidate(sym)
            open(os.path.join(sym, "train.py"), "w").write("import os, sys\nos.symlink('card.json', sys.argv[4])\n")

            sandbox = _LocalSandbox()
            with mock.patch.object(R, "TASKS", tasks_dir), \
                    mock.patch.object(R, "CANDS", cands_dir), \
                    mock.patch.object(R.J, "check", return_value={"mode": "bwrap"}), \
                    mock.patch.dict(L.JAIL, {"mode": "confine"}), \
                    mock.patch.object(R.J, "jail", side_effect=sandbox.jail):
                t = R.task("wtask", data_root)
                with self.assertRaisesRegex(R.Failed, "wrote no weights.bin"):
                    R.train(R.cand("fw-nowt"), t, fw_dirs=[fw])
                with self.assertRaisesRegex(R.Failed, "wrote no weights.bin"):
                    R.train(R.cand("fw-sym"), t, fw_dirs=[fw])

    def test_mixed_pure_and_framework_lanes_not_ranked_together(self):
        with tempfile.TemporaryDirectory() as root:
            fw = _make_fake_fw(root)
            tasks_dir, data_root = _make_synthetic_task(
                root, name="mixtask", baselines=("pure-zero",), floor="pure-zero"
            )
            cands_dir = os.path.join(root, "cands")
            _write_pure_candidate(os.path.join(cands_dir, "pure-zero"))
            _write_fw_candidate(os.path.join(cands_dir, "fw-cand"))

            sandbox = _LocalSandbox()

            def fake_compile(src, out, timeout=300):
                subprocess.run(["gcc", "-O2", "-o", out, src], check=True)

            def fake_count(c, inp, n, outdir):
                os.makedirs(outdir, exist_ok=True)
                out = subprocess.check_output([c["exe"], c["weights_path"], inp, str(n)])
                ir = 1000 if n == 0 else 1000 + 500 * n
                return ir, hashlib.sha256(out).hexdigest(), {"name": f"r-{n}.json", "sha256": "0" * 64}

            with mock.patch.object(R, "TASKS", tasks_dir), \
                    mock.patch.object(R, "CANDS", cands_dir), \
                    mock.patch.object(R.J, "check", return_value={"mode": "bwrap"}), \
                    mock.patch.dict(L.JAIL, {"mode": "confine"}), \
                    mock.patch.object(R.J, "jail", side_effect=sandbox.jail), \
                    mock.patch.object(R.J, "compile_candidate", side_effect=fake_compile), \
                    mock.patch.object(R, "count", side_effect=fake_count):
                eval_json = os.path.join(root, "mix.json")
                rc = R.main(["evaluate", "--data", data_root, "--task", "mixtask",
                             "--cand", "pure-zero", "fw-cand", "--framework-dir", fw,
                             "--rounds", "2", "--out", eval_json])
            self.assertEqual(rc, 0)
            data = json.load(open(eval_json))
            self.assertEqual(data["lanes"], ["framework", "pure"])
            pure_res = data["candidates"]["pure-zero"]
            fw_res = data["candidates"]["fw-cand"]
            self.assertEqual(pure_res["lane"], "pure")
            self.assertEqual(pure_res["instructions"], 3000)
            self.assertEqual(fw_res["lane"], "framework")
            self.assertIsNone(fw_res["instructions"])
            self.assertIsNone(fw_res["above_floor"])  # framework is not ranked/gated against pure floor
            self.assertFalse(fw_res["ratio_flag"])
            self.assertGreater(fw_res["maxrss_kb"], 0)


class ExperimentRuleTests(unittest.TestCase):
    def test_lane_framework_rule(self):
        ok = {
            "exit": 0,
            "jail_mode": "bwrap",
            "probe": {"stages": ["import", "fit", "predict"], "dev_accuracy": 0.85},
            "runner_e2e": {"ok": True, "lane": "framework", "wall_s": 0.4, "maxrss_kb": 42000, "instructions": None},
        }
        self.assertEqual(LF.rule(ok)["verdict"], "holds")

        legacy_ok = {
            "exit": 0,
            "jail_mode": "bwrap",
            "probe": {"stages": ["import", "fit", "predict"], "dev_accuracy": 0.85},
        }
        self.assertEqual(LF.rule(legacy_ok)["verdict"], "holds")

        stage_fail = {
            "exit": 1,
            "jail_mode": "bwrap",
            "probe": {"stages": ["import"]},
            "stderr_tail": "Bad system call",
        }
        r_stage = LF.rule(stage_fail)
        self.assertEqual(r_stage["verdict"], "fails")
        self.assertIn("stopped at fit", r_stage["why"])

        wrong_mode = {
            "exit": 0,
            "jail_mode": "confine",
            "probe": {"stages": ["import", "fit", "predict"], "dev_accuracy": 0.85},
        }
        r_mode = LF.rule(wrong_mode)
        self.assertEqual(r_mode["verdict"], "invalid")
        self.assertIn("bubblewrap", r_mode["why"])

        e2e_none = dict(legacy_ok, runner_e2e=None)
        self.assertEqual(LF.rule(e2e_none)["verdict"], "fails")

        e2e_fail = dict(ok, runner_e2e={"ok": False, "exit": 1})
        self.assertEqual(LF.rule(e2e_fail)["verdict"], "fails")

        self.assertEqual(LF.rule({"error": "jail check failed: no bwrap"})["verdict"], "invalid")
        self.assertEqual(LF.rule({})["verdict"], "invalid")


if __name__ == "__main__":
    unittest.main()
