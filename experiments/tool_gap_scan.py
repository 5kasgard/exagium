"""K589: which worker modules have no test, as the first evidence of an unmet capability.

PLAN: Walk worker/*.py, read every test file in the repo with the standard library only,
and list the worker modules that no test file imports or names by module name.
run() returns {"files": n_checked, "untested": [paths]}; rule() holds when untested is
non-empty and every listed path exists, fails when untested is empty, invalid when nothing
was checked.
"""
import ast, os

PLAN = (
    "List the worker/*.py modules that no test file imports or names, as a measure of "
    "capability with no check of its own. Return {'files': n_checked, 'untested': [paths]}."
)


def _module_name(path):
    return os.path.splitext(os.path.basename(path))[0]


def run():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    worker_dir = os.path.join(here, "worker")
    modules = sorted(
        f for f in os.listdir(worker_dir) if f.endswith(".py") and not f.startswith("test_")
    )
    tested = set()
    for root, _, files in os.walk(here):
        for f in files:
            if not (f.startswith("test_") and f.endswith(".py")):
                continue
            try:
                tree = ast.parse(open(os.path.join(root, f), encoding="utf-8",
                                      errors="replace").read())
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    tested.update(a.name.split(".")[0] for a in n.names)
                elif isinstance(n, ast.ImportFrom) and n.module:
                    tested.add(n.module.split(".")[0])
    untested = ["worker/" + f for f in modules if _module_name(f) not in tested]
    return {"files": len(modules), "untested": untested}


def rule(result):
    if not isinstance(result, dict) or not isinstance(result.get("untested"), list):
        return {"verdict": "invalid", "why": "result is not the expected dict shape"}
    if result.get("files", 0) == 0:
        return {"verdict": "invalid", "why": "no worker modules were checked (files == 0)"}
    if not result["untested"]:
        return {"verdict": "fails", "why": "every worker module is named by some test"}
    missing = [p for p in result["untested"]
               if not os.path.exists(os.path.join(os.path.dirname(os.path.dirname(
                   os.path.abspath(__file__))), p))]
    if missing:
        return {"verdict": "invalid", "why": "listed paths do not exist: " + ", ".join(missing)}
    return {"verdict": "holds", "why": f"{len(result['untested'])} of {result['files']} "
                                       f"worker modules have no test that imports or names them"}
