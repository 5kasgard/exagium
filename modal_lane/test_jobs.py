"""Every Modal job is a file `modal run` can take and the lane can record: it defines `app`, one local entrypoint whose
result is written with -w (so it returns str), and every function names a timeout (no open-ended billing)."""
import ast, glob, os, unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def deco_name(d):
    f = d.func if isinstance(d, ast.Call) else d
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


class Jobs(unittest.TestCase):
    def test_jobs_have_app_one_entrypoint_and_timeouts(self):
        jobs = sorted(glob.glob(os.path.join(HERE, "jobs", "*.py")))
        self.assertTrue(jobs)
        for path in jobs:
            with open(path) as fh:
                tree = ast.parse(fh.read())
            names = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
            self.assertIn("app", names, path)
            fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            entries = [f for f in fns if any(deco_name(d) == "local_entrypoint" for d in f.decorator_list)]
            self.assertEqual(len(entries), 1, path)
            self.assertEqual(getattr(entries[0].returns, "id", None), "str", f"{path}: -w needs a str result")
            for f in fns:
                for d in f.decorator_list:
                    if deco_name(d) == "function":
                        self.assertTrue(isinstance(d, ast.Call) and any(k.arg == "timeout" for k in d.keywords),
                                        f"{path}:{f.name} has no timeout")


if __name__ == "__main__":
    unittest.main()
