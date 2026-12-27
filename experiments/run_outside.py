"""Outside wrapper: measure one child process tree from the parent. measure(argv, timeout_s) is a pure function; no experiment yet."""
import os, signal, subprocess, time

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


def agree(self_rep, outside, overhead_s):
    """Does the run's own telemetry (run_one.Telemetry dict: self CPU, run() wall) agree with the outside measure() record?
    True only if self CPU <= outside user_s + sys_s + overhead_s and self wall_s <= outside wall_s. Any missing reading: None, with the reason."""
    s_wall = self_rep.get("wall_s")
    su, ss = self_rep.get("self_cpu_user_s"), self_rep.get("self_cpu_system_s")
    s_cpu = su + ss if su is not None and ss is not None else None
    missing = [n for n, v in (("self wall_s", s_wall), ("self cpu", s_cpu), ("outside wall_s", outside.get("wall_s")),
                              ("outside user_s", outside.get("user_s")), ("outside sys_s", outside.get("sys_s")),
                              ("overhead_s", overhead_s)) if v is None]
    if missing:
        return {"agree": None, "why": "unreadable: " + ", ".join(missing)}
    cpu_limit = outside["user_s"] + outside["sys_s"] + overhead_s
    if s_cpu > cpu_limit:
        return {"agree": False, "why": f"cpu disagrees: self {s_cpu} s > outside {cpu_limit} s (with overhead)"}
    if s_wall > outside["wall_s"]:
        return {"agree": False, "why": f"wall disagrees: self {s_wall} s > outside {outside['wall_s']} s"}
    return {"agree": True, "why": "cpu and wall agree"}


def run():
    return {"status": "not_run", "note": "measure() is a pure function; no experiment is run from here"}


def rule(r):
    return {"verdict": "invalid", "why": "stub: no experiment yet (K512 builds the measurement only)"}
