"""Cross-check perf's instruction count against cachegrind's Ir on one fixed workload.

perf writes its CSV counter lines to stderr, so parse_perf_stderr reads stderr.
"""
import importlib.util
import os
import platform
import re
import shutil
import subprocess

PLAN = (
    "Read the instructions:u count from `perf stat -x, -e instructions:u` on a fixed workload "
    "and cross-check it against cachegrind's Ir on the same workload, within a stated band: "
    "perf_ir and cachegrind_ir must agree within 5 percent on the fixed command. "
    "Holds only if a readable PMU counts and the two agree; fails if no PMU is readable or they disagree; "
    "invalid if cachegrind gives no count."
)

META = {"experiment": "perf_xcheck"}


def parse_perf_stderr(text):
    """Return the integer instructions:u count from perf's CSV line, or None if not counted/supported."""
    for line in text.splitlines():
        f = line.strip().split(",")
        if len(f) < 3 or "instructions:u" not in f[2]:
            continue
        if f[0].strip() in ("<not supported>", "<not counted>"):
            return None
        try:
            return int(f[0])
        except ValueError:
            return None
    return None


FIXED = ["python3", "-c", "s = 0\nfor i in range(1000000):\n    s += i"]


def _perf():
    if shutil.which("perf") is None:
        return None, "perf is not on PATH"
    try:
        p = subprocess.run(["perf", "stat", "-x,", "-e", "instructions:u", "--"] + FIXED,
                           capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"perf did not run: {e}"
    n = parse_perf_stderr(p.stderr)
    if n is None:
        return None, "instructions:u not readable from perf stderr (no readable PMU or not counted)"
    return n, ""


def _cachegrind():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "counter", "count.py")
    try:
        spec = importlib.util.spec_from_file_location("exagium_count", path)
        K = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(K)
    except Exception as e:
        return None, f"counter/count.py did not load: {e}"
    try:
        r = K.count(FIXED, reps=1)
    except Exception as e:
        return None, f"count() failed: {e}"
    ir = r.get("Ir") if isinstance(r, dict) else None
    if isinstance(ir, bool) or not isinstance(ir, int):
        return None, "count() gave no integer total Ir"
    return ir, None


QEMU_PLUGIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libinsn.so")


def parse_qemu_output(text):
    """Return the total instruction count from the instruction-count plugin's output, or None if there is no such line."""
    found = re.findall(r"(?im)^\s*(?:total\s+)?(?:insns|instructions)\s*[:=]\s*(\d+)\s*$", text)
    return int(found[-1]) if found else None


def qemu_count(cmd):
    """Return (instruction count, '') for cmd under user-mode qemu with the plugin, or (None, reason)."""
    arch = platform.machine()
    binary = {"x86_64": "qemu-x86_64", "amd64": "qemu-x86_64", "aarch64": "qemu-aarch64", "arm64": "qemu-aarch64"}.get(arch)
    if binary is None:
        return None, f"no user-mode qemu for host arch {arch}"
    if shutil.which(binary) is None:
        return None, f"{binary} is not on PATH"
    if not os.path.isfile(QEMU_PLUGIN):
        return None, "instruction-count plugin libinsn.so is absent"
    try:
        p = subprocess.run([binary, "-plugin", f"file={QEMU_PLUGIN}", "--"] + list(cmd),
                           capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"qemu did not run: {e}"
    n = parse_qemu_output(p.stdout + p.stderr)
    if n is None:
        return None, "no instruction total in qemu plugin output"
    return n, ""


def run():
    perf_ir, perf_why = _perf()
    cg_ir, cg_why = _cachegrind()
    qemu_ir, qemu_why = qemu_count(FIXED)
    return {"perf_ir": perf_ir, "perf_why": perf_why, "cachegrind_ir": cg_ir, "cachegrind_why": cg_why,
            "qemu_ir": qemu_ir, "qemu_why": qemu_why}


def rule(result):
    c = result.get("cachegrind_ir")
    have = [(name, n) for name, n in (("perf", result.get("perf_ir")), ("qemu", result.get("qemu_ir"))) if n is not None]
    if not have:
        return {"verdict": "invalid", "why": f"no independent count (perf_why: {result.get('perf_why')}; qemu_why: {result.get('qemu_why')})"}
    if c is None:
        return {"verdict": "invalid", "why": f"no cachegrind Ir count (cachegrind_why: {result.get('cachegrind_why')})"}
    agree = [(name, n) for name, n in have if abs(n - c) <= 0.05 * c]
    if agree:
        names = ", ".join(f"{name} {n}" for name, n in agree)
        return {"verdict": "holds", "why": f"{names} agree with cachegrind {c} within 5 percent; chosen: {agree[0][0]}"}
    names = ", ".join(f"{name} {n}" for name, n in have)
    return {"verdict": "fails", "why": f"{names} differ from cachegrind {c} by more than 5 percent"}
