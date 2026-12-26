"""Outside wrapper: measure one child process tree from the parent. run_outside(name, out_dir) runs experiments/run_one.py."""
import os, signal, subprocess, sys, time

PLAN = "Measure one child process tree from outside: wall time, CPU, peak memory and exit or signal of argv, killed on timeout. Measurement only, no claim."
FIELDS = ("wall_s", "user_s", "sys_s", "peak_rss_kb", "exit_code", "signal", "kill_s")
WAIT4 = getattr(os, "wait4", None)


def _wait(pid, flags):
    """(pid, status, rusage or None) for the child; rusage only where os.wait4 exists."""
    if WAIT4 is not None:
        return WAIT4(pid, flags)
    done, status = os.waitpid(pid, flags)
    return done, status, None


def measure(argv, timeout_s):
    r = {k: None for k in FIELDS}
    r.update(killed=False, reason=None, reasons={"kill_s": "not killed"})
    t0 = time.monotonic()
    try:
        p = subprocess.Popen(argv, start_new_session=True)   # its own process group, so a kill takes the whole tree
    except OSError as e:
        r["reasons"] = {k: f"could not start: {type(e).__name__}" for k in FIELDS}
        return r
    deadline = t0 + timeout_s
    done, status, ru = _wait(p.pid, os.WNOHANG)
    while not done:
        if time.monotonic() >= deadline:
            tk = time.monotonic()
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass   # already gone: waited for below
            done, status, ru = _wait(p.pid, 0)
            r.update(kill_s=round(time.monotonic() - tk, 6), killed=True, reason="timeout", reasons={})
            break
        time.sleep(0.01)
        done, status, ru = _wait(p.pid, os.WNOHANG)
    r["wall_s"] = round(time.monotonic() - t0, 6)
    if os.WIFSIGNALED(status):
        r["signal"] = os.WTERMSIG(status)
        r["reasons"]["exit_code"] = "killed by signal"
    else:
        r["exit_code"] = os.WEXITSTATUS(status)
    if ru is None:
        r["reasons"].update(user_s="no wait4", sys_s="no wait4", peak_rss_kb="no wait4")
    else:
        r.update(user_s=round(ru.ru_utime, 6), sys_s=round(ru.ru_stime, 6), peak_rss_kb=ru.ru_maxrss)
    return r


def run_outside(name, out_dir, timeout_s=600):
    """Run experiments/run_one.py as a child from an absolute argv (repo root from __file__, so cwd does not matter) and return its measurement record with 'name' and 'exit'."""
    argv = [sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_one.py"), name, out_dir]
    r = measure(argv, timeout_s)
    r["name"] = name
    r["exit"] = r["exit_code"]
    if r["exit"] is None:
        r["exit_reason"] = f"killed by signal {r['signal']}"
    return r


def run():
    return {"status": "not_run", "note": "measure() is a pure function; no experiment is run from here"}


def rule(r):
    return {"verdict": "invalid", "why": "stub: no experiment yet (K512 builds the measurement only)"}
