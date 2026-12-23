#!/usr/bin/env python3
"""Run one experiment and apply its own rule (experiments/README.md). python3 -I experiments/run_one.py NAME OUT_DIR [--draft]
Exit 0 with OUT_DIR/result.json and verdict.json whatever the verdict; exit 1 if the experiment could not run or its
rule gave no valid verdict (verdict.json then says invalid, with the reason).
--draft runs a file that is not committed yet, only to see whether a verdict comes out (worker/code_job.py dry_run); its
verdict.json says "draft": true and is never a result.
verdict.json also carries "telemetry": what run() cost, measured here and never part of the verdict (Telemetry below)."""
import hashlib, importlib.util, json, os, re, signal, subprocess, sys, time, traceback
try:
    import resource
except ImportError:   # not a Unix: CPU is then unavailable, not zero
    resource = None

HERE = os.path.dirname(os.path.abspath(__file__))
VERDICTS = ("holds", "fails", "invalid")


def load(name):
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise SystemExit(f"bad experiment name: {name!r}")
    path = os.path.join(HERE, name + ".py")
    # -I leaves the script's folder off sys.path, so an experiment importing a sibling (anomaly_scale -> anomaly_baseline)
    # crashed before writing a verdict: K202 lost twice (runs 49606108924, 49696355306, ModuleNotFoundError)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location(f"experiment_{name}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for k in ("PLAN", "run", "rule"):
        if not hasattr(m, k):
            raise SystemExit(f"{name}: no {k} (see experiments/README.md)")
    return m, path


class Telemetry:
    """Wall time and CPU of run() alone, returned or raised (Q101: verdicts held only whole-second start and finish times).
    A reading that could not be taken is null with its reason in "unavailable"; 0.0 is only ever a measured zero.
    A child counts with its whole CPU at the moment it is waited for (getrusage RUSAGE_CHILDREN): one still running, or never
    waited for, is missing from waited_children_*, and one started before run() but waited for in it brings its earlier CPU.
    With SIGCHLD ignored the kernel leaves children out, so that is null (seen only if still ignored when run() ends).
    Left out because these readings cannot support them: peak memory of the process tree (ru_maxrss is one process's peak) and
    the share of work a GPU could batch. A run killed from outside (the job's time limit, SIGKILL, os._exit) writes no
    telemetry: no evidence, not a measurement."""
    CPU = (("self", "RUSAGE_SELF"), ("waited_children", "RUSAGE_CHILDREN"))

    def __init__(self):
        self.why = {}
        self.cpu0 = self._cpu()
        self.wall0 = self._read("wall_s", time.monotonic)   # innermost: the wall time leaves out the CPU readings

    def _read(self, field, clock):
        try:
            return clock()
        except (Exception, SystemExit) as e:   # a clock run() has replaced must not change the verdict; its str() may raise too
            self.why.setdefault(field, f"reading failed: {type(e).__name__}")

    def _cpu(self):
        got = {}
        for who, const in self.CPU:
            u = self._read(who, lambda: resource.getrusage(getattr(resource, const))) if resource else None
            for kind in ("user", "system"):
                field = f"{who}_cpu_{kind}_s"
                got[field] = getattr(u, f"ru_{kind[0]}time", None)
                if got[field] is None:
                    self.why.setdefault(field, self.why.get(who) or (
                        "no such field in the reading" if resource else "no resource module on this platform"))
            self.why.pop(who, None)
        if hasattr(signal, "SIGCHLD") and signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN:
            for kind in ("user", "system"):
                self.why.setdefault(f"waited_children_cpu_{kind}_s", "SIGCHLD is ignored: the kernel does not count children")
        return got

    def stop(self, outcome):
        now = {"wall_s": self._read("wall_s", time.monotonic)}
        now.update(self._cpu())
        spent = {}
        for field, start in {"wall_s": self.wall0, **self.cpu0}.items():
            spent[field] = None
            if field in self.why:
                continue
            d = self._read(field, lambda: float(now[field] - start))   # run() shares this process and may have replaced a clock
            if d is not None and 0 <= d < float("inf"):
                spent[field] = round(d, 6)
            else:
                self.why.setdefault(field, f"reading not usable: difference {d}")
        return {"version": 1, "scope": "run() only", "run": outcome, **spent, "unavailable": self.why}


def main(name, out, draft=False):
    os.makedirs(out, exist_ok=True)
    m, path = load(name)
    # F017 (review 2026-11-22): "the rule was fixed before the run" was enforced by nothing - a tracked experiment
    # edited but not committed could run() and rule() from bytes that differ from its recorded commit. Refuse a
    # modified tracked file; untracked ad-hoc files cannot be dispatched (the workflow schedules committed
    # experiments only). content_sha256 below pins the exact bytes that ran either way.
    st = subprocess.run(["git", "status", "--porcelain", "--", path], capture_output=True, text=True, cwd=HERE).stdout.strip()
    if st and not st.startswith("??") and not draft:
        raise SystemExit(f"{name}: the experiment file has uncommitted changes ({st[:80]}); commit it before running it")
    commit = subprocess.run(["git", "log", "-1", "--format=%H %cI", "--", path], capture_output=True, text=True, cwd=HERE).stdout.strip()
    meta = {"name": name, "plan": m.PLAN, "file": os.path.relpath(path, os.path.dirname(HERE)), "file_commit": commit,
            "content_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if draft:
        meta["draft"] = True
    clock = Telemetry()
    try:
        try:
            result = m.run()
        except BaseException:
            meta["telemetry"] = clock.stop("raised")
            raise
        meta["telemetry"] = clock.stop("returned")
        json.dumps(result)
    except (Exception, SystemExit):   # sys.exit() in run() left no verdict at all
        v = {"verdict": "invalid", "why": "run() failed: " + traceback.format_exc()[-1500:]}
        json.dump(dict(meta, verdict=v), open(os.path.join(out, "verdict.json"), "w"), indent=1)
        print(json.dumps(v)); return 1
    json.dump(result, open(os.path.join(out, "result.json"), "w"), indent=1)
    try:
        v = m.rule(result)
        ok = isinstance(v, dict) and v.get("verdict") in VERDICTS and isinstance(v.get("why"), str)
    except (Exception, SystemExit):
        v, ok = {"why": "rule() failed: " + traceback.format_exc()[-1500:]}, False
    if not ok:
        v = {"verdict": "invalid", "why": v["why"] if isinstance(v, dict) and str(v.get("why")).startswith("rule() failed: ")
             else f"rule gave no valid verdict: {str(v)[:500]}"}
    json.dump(dict(meta, verdict=v, finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
              open(os.path.join(out, "verdict.json"), "w"), indent=1)
    print(json.dumps(v))
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--draft"]):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:] == ["--draft"]))
