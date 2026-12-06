"""P26b: DriftMonitor for per-(engine, model) ok-rate and latency drift on ledger/calls.jsonl."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
import statistics
import subprocess

TARGET_KEY = "nvidia|openai/gpt-oss-120b"

DEFAULT_THRESHOLDS = {
    "min_baseline_n": 5,
    "min_eval_ok_n": 5,
    "min_eval_lat_n": 10,
    "ok_delta_threshold": -0.15,
    "ok_z_threshold": -3.0,
    "lat_ratio_threshold": 2.0,
    "lat_z_threshold": 3.5,
}

PLAN = (
    "P26b: On origin/worker-runs:ledger/calls.jsonl, split records by UTC date of `t` into "
    "baseline (first 2 distinct UTC days) and evaluation (UTC days 3+). For each (engine, model) "
    "with baseline n >= 5, fit ok-rate (Wilson 95% CI) and robust ok-only latency baseline "
    "(median, IQR, MAD). On days 3+, flag ok-rate drop if eval n >= 5, delta_ok <= -0.15, and "
    "(two-proportion z <= -3.0 or 95% Wilson CIs do not overlap); flag latency shift on ok calls "
    "if base ok n >= 5, eval ok n >= 10, eval_median / base_median > 2.0, and robust z > 3.5. "
    "Decision rule: invalid if data cannot be read or has < 3 distinct UTC days; holds iff "
    "nvidia|openai/gpt-oss-120b is flagged and at most 1 other (engine, model) is flagged; "
    "fails otherwise."
)


def _wilson_ci(k, n, z=1.96):
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _latency_stats(values):
    if not values:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "median": None,
            "iqr": None,
            "mad": None,
            "robust_scale": None,
        }
    s = sorted(float(v) for v in values)
    n = len(s)
    med = statistics.median(s)
    q1 = _quantile(s, 0.25)
    q3 = _quantile(s, 0.75)
    iqr = q3 - q1
    mad = statistics.median([abs(v - med) for v in s])
    mean = statistics.fmean(s)
    std = statistics.stdev(s) if n >= 2 else 0.0
    robust_scale = max(1.4826 * mad, iqr / 1.349, 0.1 * med, 0.05)
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "median": round(med, 4),
        "iqr": round(iqr, 4),
        "mad": round(mad, 4),
        "robust_scale": round(robust_scale, 4),
    }


def _model_key(engine, model):
    return f"{engine}|{model}"


def _parse_utc_date(ts_str):
    if not isinstance(ts_str, str) or not ts_str:
        raise ValueError(f"missing timestamp: {ts_str!r}")
    dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.date().isoformat()


class DriftMonitor:
    """Monitors per-(engine, model) ok-rate and ok-call latency against a fitted baseline."""

    def __init__(
        self,
        min_baseline_n=DEFAULT_THRESHOLDS["min_baseline_n"],
        min_eval_ok_n=DEFAULT_THRESHOLDS["min_eval_ok_n"],
        min_eval_lat_n=DEFAULT_THRESHOLDS["min_eval_lat_n"],
        ok_delta_threshold=DEFAULT_THRESHOLDS["ok_delta_threshold"],
        ok_z_threshold=DEFAULT_THRESHOLDS["ok_z_threshold"],
        lat_ratio_threshold=DEFAULT_THRESHOLDS["lat_ratio_threshold"],
        lat_z_threshold=DEFAULT_THRESHOLDS["lat_z_threshold"],
    ):
        self.min_baseline_n = min_baseline_n
        self.min_eval_ok_n = min_eval_ok_n
        self.min_eval_lat_n = min_eval_lat_n
        self.ok_delta_threshold = ok_delta_threshold
        self.ok_z_threshold = ok_z_threshold
        self.lat_ratio_threshold = lat_ratio_threshold
        self.lat_z_threshold = lat_z_threshold
        self.baselines = {}

    def _summarize_group(self, recs):
        n = len(recs)
        ok_recs = [r for r in recs if bool(r.get("ok"))]
        ok_count = len(ok_recs)
        ok_rate = ok_count / n if n > 0 else 0.0
        lo, hi = _wilson_ci(ok_count, n)
        se = math.sqrt(ok_rate * (1.0 - ok_rate) / n) if n > 0 else 0.0
        status_counts = dict(sorted(Counter(str(r.get("status")) for r in recs).items()))
        lat_vals = [
            float(r["latency_s"])
            for r in ok_recs
            if isinstance(r.get("latency_s"), (int, float))
        ]
        lat = _latency_stats(lat_vals)
        return {
            "n": n,
            "ok_count": ok_count,
            "ok_rate": round(ok_rate, 6),
            "binomial_se": round(se, 6),
            "wilson_ci": [round(lo, 6), round(hi, 6)],
            "status_counts": status_counts,
            "latency_ok": lat,
        }

    def fit(self, records):
        grouped = defaultdict(list)
        for rec in records:
            engine = rec.get("engine") or "unknown"
            model = rec.get("model") or "unknown"
            grouped[(engine, model)].append(rec)

        self.baselines = {}
        for (engine, model), recs in sorted(grouped.items()):
            summary = self._summarize_group(recs)
            summary["engine"] = engine
            summary["model"] = model
            summary["eligible"] = summary["n"] >= self.min_baseline_n
            self.baselines[_model_key(engine, model)] = summary
        return self

    def report(self, records):
        grouped = defaultdict(list)
        for rec in records:
            engine = rec.get("engine") or "unknown"
            model = rec.get("model") or "unknown"
            grouped[(engine, model)].append(rec)

        all_keys = sorted(set(self.baselines.keys()) | {_model_key(e, m) for e, m in grouped.keys()})
        results = {}
        for key in all_keys:
            engine, model = key.split("|", 1)
            base = self.baselines.get(key)
            eval_recs = grouped.get((engine, model), [])
            eval_summary = self._summarize_group(eval_recs) if eval_recs else None

            reasons = []
            delta_ok = None
            z_ok = None
            lat_ratio = None
            z_lat = None

            if base is None:
                note = "no_baseline"
            elif not base["eligible"]:
                note = f"insufficient_baseline_n({base['n']}<{self.min_baseline_n})"
            elif eval_summary is None:
                note = "no_eval_records"
            else:
                note = "evaluated"
                # 1. Ok-rate drop test
                n0 = base["n"]
                k0 = base["ok_count"]
                p0 = k0 / n0
                n1 = eval_summary["n"]
                k1 = eval_summary["ok_count"]
                p1 = k1 / n1
                delta_ok = round(p1 - p0, 6)
                p_pool = (k0 + k1) / (n0 + n1)
                se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n0 + 1.0 / n1))
                z_ok_val = (p1 - p0) / se_pool if se_pool > 0 else 0.0
                z_ok = round(z_ok_val, 4)

                wilson_non_overlap = eval_summary["wilson_ci"][1] < base["wilson_ci"][0]
                if (
                    n1 >= self.min_eval_ok_n
                    and (p1 - p0) <= self.ok_delta_threshold
                    and (z_ok_val <= self.ok_z_threshold or wilson_non_overlap)
                ):
                    reasons.append(
                        f"ok_rate_drop(delta={delta_ok:+.3f}, z={z_ok:.2f}, "
                        f"p0={p0:.3f}->p1={p1:.3f})"
                    )

                # 2. Latency shift test (ok calls only)
                b_lat = base["latency_ok"]
                e_lat = eval_summary["latency_ok"]
                if (
                    b_lat["n"] >= self.min_baseline_n
                    and e_lat["n"] >= self.min_eval_lat_n
                    and b_lat["median"] is not None
                    and e_lat["median"] is not None
                ):
                    b_med = b_lat["median"]
                    e_med = e_lat["median"]
                    lat_ratio_val = e_med / max(b_med, 1e-6)
                    lat_ratio = round(lat_ratio_val, 4)
                    se_med = 1.2533 * b_lat["robust_scale"] * math.sqrt(
                        1.0 / b_lat["n"] + 1.0 / e_lat["n"]
                    )
                    z_lat_val = (e_med - b_med) / se_med if se_med > 0 else 0.0
                    z_lat = round(z_lat_val, 4)
                    if lat_ratio_val > self.lat_ratio_threshold and z_lat_val > self.lat_z_threshold:
                        reasons.append(
                            f"latency_shift(ratio={lat_ratio:.2f}x, z={z_lat:.2f}, "
                            f"med0={b_med:.2f}s->med1={e_med:.2f}s)"
                        )

            results[key] = {
                "engine": engine,
                "model": model,
                "note": note,
                "baseline": base,
                "eval": eval_summary,
                "delta_ok": delta_ok,
                "z_ok": z_ok,
                "lat_ratio": lat_ratio,
                "z_lat": z_lat,
                "flagged": bool(reasons),
                "reasons": reasons,
            }
        return results


def _load_calls_jsonl():
    override = os.environ.get("EXAGIUM_CALLS_JSONL")
    if override:
        with open(override, "r", encoding="utf-8") as f:
            raw = f.read()
        source = override
    else:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            ["git", "show", "origin/worker-runs:ledger/calls.jsonl"],
            capture_output=True,
            text=True,
            cwd=repo_root,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git show failed: {proc.stderr.strip()}")
        raw = proc.stdout
        source = "origin/worker-runs:ledger/calls.jsonl"

    records = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(json.loads(line))
    return source, records


def run():
    try:
        source, records = _load_calls_jsonl()
    except Exception as exc:
        return {"status": "invalid", "reason": f"failed to load calls.jsonl: {exc}", "dates": []}

    if not records:
        return {"status": "invalid", "reason": "calls.jsonl is empty", "dates": []}

    by_date = defaultdict(list)
    for rec in records:
        try:
            d = _parse_utc_date(rec.get("t"))
        except Exception as exc:
            return {"status": "invalid", "reason": f"invalid timestamp in record: {exc}", "dates": []}
        by_date[d].append(rec)

    dates = sorted(by_date.keys())
    if len(dates) < 3:
        return {
            "status": "invalid",
            "reason": f"need >= 3 distinct UTC days, found {len(dates)}: {dates}",
            "dates": dates,
        }

    baseline_dates = dates[:2]
    eval_dates = dates[2:]
    baseline_records = [r for d in baseline_dates for r in by_date[d]]
    eval_records = [r for d in eval_dates for r in by_date[d]]

    monitor = DriftMonitor()
    monitor.fit(baseline_records)
    models_report = monitor.report(eval_records)
    flagged = sorted(k for k, v in models_report.items() if v["flagged"])

    return {
        "status": "ok",
        "source": source,
        "dates": dates,
        "baseline_dates": baseline_dates,
        "eval_dates": eval_dates,
        "baseline_n": len(baseline_records),
        "eval_n": len(eval_records),
        "thresholds": dict(DEFAULT_THRESHOLDS),
        "models": models_report,
        "flagged": flagged,
    }


def rule(result):
    if not isinstance(result, dict) or result.get("status") != "ok":
        why = result.get("reason", "non-ok status") if isinstance(result, dict) else "invalid result"
        return {"verdict": "invalid", "why": str(why)}
    dates = result.get("dates") or []
    if len(dates) < 3 or not isinstance(result.get("models"), dict):
        return {"verdict": "invalid", "why": "missing models report or < 3 UTC days"}

    models = result["models"]
    target_info = models.get(TARGET_KEY)
    target_flagged = bool(target_info and target_info.get("flagged"))
    other_flagged = sorted(
        k for k, v in models.items() if k != TARGET_KEY and isinstance(v, dict) and v.get("flagged")
    )

    if target_flagged and len(other_flagged) <= 1:
        return {
            "verdict": "holds",
            "why": (
                f"target {TARGET_KEY} flagged ({target_info.get('reasons')}); "
                f"other flagged ({len(other_flagged)} <= 1): {other_flagged}"
            ),
        }

    parts = []
    if not target_flagged:
        parts.append(f"target {TARGET_KEY} was NOT flagged")
    if len(other_flagged) > 1:
        parts.append(f"{len(other_flagged)} (> 1) other models flagged: {other_flagged}")
    return {"verdict": "fails", "why": "; ".join(parts)}
