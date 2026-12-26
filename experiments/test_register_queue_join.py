import os
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import register_queue_join as m  # noqa: E402

Q = {"items": []}
REG = [{"id": "F1", "status": "open"}]


def fake_rev(stdout_for):
    def f(args, **kw):
        path = args[2].split(":", 1)[1]
        return subprocess.CompletedProcess(args, 0, stdout=stdout_for(path) + "0" * 20 + "\n", stderr="")
    return f


class RegisterQueueJoinRun(unittest.TestCase):
    def test_mismatched_blob_is_missing(self):
        with mock.patch.object(m.graph_truth, "load", return_value=(Q, REG, m.COMMIT)), \
                mock.patch.object(m.subprocess, "run", side_effect=fake_rev(lambda p: "f" * 12)):
            self.assertEqual(m.run(), {"missing": True})

    def test_read_failure_is_missing(self):
        err = subprocess.CalledProcessError(128, "git show")
        with mock.patch.object(m.graph_truth, "load", side_effect=err):
            self.assertEqual(m.run(), {"missing": True})

    def test_matching_prefix_returns_rows_and_queue(self):
        with mock.patch.object(m.graph_truth, "load", return_value=(Q, REG, m.COMMIT)), \
                mock.patch.object(m.subprocess, "run", side_effect=fake_rev(lambda p: m.BLOBS[p])):
            r = m.run()
        self.assertFalse(r["missing"])
        self.assertEqual(r["rows"], REG)
        self.assertEqual(r["queue"], Q)
        self.assertEqual(r["commit"], m.COMMIT)


if __name__ == "__main__":
    unittest.main()
