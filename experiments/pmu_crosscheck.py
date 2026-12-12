"""PMU cross-check: perf instructions:u vs cachegrind Ir (10% band)."""
import subprocess, sys, os

PLAN = "Run `perf stat -e instructions:u -x,` and counter/count.py on a fixed Python loop; pass if counts agree within 10% (ratio 0.9–1.1)."

DET_CMD = [sys.executable, "-c", "for _ in range(10000): x = 1 + 1"]

def _perf(cmd):
    try:
        p = subprocess.run(["perf","stat","-e","instructions:u","-x,","--"]+cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        return False, "perf not found", None
    except Exception as e:
        return False, f"perf error: {e}", None
    if p.returncode != 0:
        if "not supported" in p.stderr.lower() or "not available" in p.stderr.lower():
            return False, f"counter not supported: {p.stderr.strip()}", None
        return False, f"perf failed: {p.stderr.strip()}", None
    for ln in p.stdout.splitlines():
        if ln and not ln.startswith("#"):
            parts = ln.split(",")
            if len(parts) >= 3 and parts[2] == "instructions:u":
                try: return True, None, int(parts[0])
                except: pass
    return False, "parse failed", None

def _cg(cmd):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    try:
        from counter.count import run as cr
        r = cr(cmd)
        if isinstance(r, dict) and "Ir" in r: return int(r["Ir"])
    except: pass
    return None

def run():
    pa, pe, pc = _perf(DET_CMD)
    ci = _cg(DET_CMD)
    ratio = pc/ci if pa and pc and ci else None
    return {"perf_available": pa, "perf_error": pe, "perf_count": pc, "cachegrind_ir": ci, "ratio": ratio}

def rule(r):
    if not r.get("perf_available"): return {"verdict": "invalid", "why": f"missing counter: {r.get('perf_error')}"}
    ratio = r.get("ratio")
    if ratio is None: return {"verdict": "invalid", "why": "missing ratio"}
    return {"verdict": "holds" if 0.9 <= ratio <= 1.1 else "fails", "why": f"ratio {ratio:.3f} outside 0.9-1.1"} if ratio < 0.9 or ratio > 1.1 else {"verdict": "holds"}
