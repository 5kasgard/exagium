"""Worker cards: declared limits with sources, measured outcomes, and pre-call checks.

Stdlib-only module (queue item P20a). Every non-None declared limit cites an
exact source in the repository; unknown or unsourced limits are explicitly None.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

try:
    from router import engines as _engines
except Exception:  # pragma: no cover - standalone python3 -I execution
    _engines = None


def join_attempts(
    graded: list[dict[str, Any]], costs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Join graded attempts with parsed call costs by attempt id.

    Args:
        graded: List of dicts, each having an 'attempt' key whose value is a dict
                that may contain an 'id' field.
        costs: List of parse_call_line records, each may have 'attempt_id' and 'cost'.

    Returns:
        List of dicts, one per graded attempt, each with:
        - 'attempt': the original attempt dict
        - 'cost': summed cost of matched calls (None if no matches or all costs None)
        - 'matched_calls': number of cost records that matched this attempt's id
        Attempts with no 'id' get cost None and matched_calls 0.
    """
    # Build a mapping from attempt_id to list of costs
    cost_by_id: dict[str, list[float | None]] = {}
    for c in costs:
        aid = c.get("attempt_id")
        if not isinstance(aid, str) or not aid:
            continue
        cost = c.get("cost")
        if cost is not None and not isinstance(cost, (int, float)):
            continue
        cost_by_id.setdefault(aid, []).append(cost)

    result = []
    for g in graded:
        attempt = g.get("attempt") if isinstance(g, dict) else None
        if not isinstance(attempt, dict):
            result.append({"attempt": attempt, "cost": None, "matched_calls": 0})
            continue

        aid = attempt.get("id")
        if not isinstance(aid, str) or not aid:
            result.append({"attempt": attempt, "cost": None, "matched_calls": 0})
            continue

        matched = cost_by_id.get(aid, [])
        matched_count = len(matched)
        # Sum only non-None costs; if all are None or no matches, cost is None
        non_none = [c for c in matched if c is not None]
        if non_none:
            total_cost = sum(non_none)
        else:
            total_cost = None
        result.append({"attempt": attempt, "cost": total_cost, "matched_calls": matched_count})

    return result


def _lim(value: Any, source: str | None) -> dict[str, Any]:
    if value is not None and not (isinstance(source, str) and source.strip()):
        raise ValueError("every non-None limit must cite a non-empty source")
    return {"value": value, "source": source}


_TIMEOUT_LIM = _lim(180, "router/engines.py:19 (TIMEOUT = 180)")

POOL_CAPS: dict[str, dict[str, dict[str, Any]]] = {
    "anthropic": {
        "timeout_s": _TIMEOUT_LIM,
        "daily_calls_cap": _lim(200, "worker/ledger.py:28 (CAPS['anthropic']['calls'] = 200)"),
        "daily_neurons_cap": _lim(None, None),
        "rolling_24h_neurons_cap": _lim(None, None),
        "daily_usd_cap": _lim(0.30, "worker/ledger.py:28 (CAPS['anthropic']['usd'] = 0.30)"),
    },
    "cloudflare": {
        "timeout_s": _TIMEOUT_LIM,
        "daily_calls_cap": _lim(500, "worker/ledger.py:25 (CAPS['cloudflare']['calls'] = 500)"),
        "daily_neurons_cap": _lim(5000, "worker/ledger.py:25 (CAPS['cloudflare']['neurons'] = 5000, half of 10,000/day)"),
        "rolling_24h_neurons_cap": _lim(9000, "worker/ledger.py:33 (ROLLING_NEURONS = 9000, measured 2026-11-20)"),
        "daily_usd_cap": _lim(None, None),
    },
    "groq": {
        "timeout_s": _TIMEOUT_LIM,
        "daily_calls_cap": _lim(500, "worker/ledger.py:25 (CAPS['groq']['calls'] = 500, half of 1,000/day)"),
        "daily_neurons_cap": _lim(None, None),
        "rolling_24h_neurons_cap": _lim(None, None),
        "daily_usd_cap": _lim(None, None),
    },
    "nvidia": {
        "timeout_s": _TIMEOUT_LIM,
        "daily_calls_cap": _lim(1000, "worker/ledger.py:25 (CAPS['nvidia']['calls'] = 1000, owner 2026-11-20)"),
        "daily_neurons_cap": _lim(None, None),
        "rolling_24h_neurons_cap": _lim(None, None),
        "daily_usd_cap": _lim(None, None),
    },
    "openrouter": {
        "timeout_s": _TIMEOUT_LIM,
        "daily_calls_cap": _lim(500, "worker/ledger.py:26,30-32 (CAPS['openrouter']['calls'] = 500, half of 1,000/day)"),
        "daily_neurons_cap": _lim(None, None),
        "rolling_24h_neurons_cap": _lim(None, None),
        "daily_usd_cap": _lim(None, None),
    },
    "openrouter_paid": {
        "timeout_s": _TIMEOUT_LIM,
        "daily_calls_cap": _lim(100, "worker/ledger.py:27 (CAPS['openrouter_paid']['calls'] = 100)"),
        "daily_neurons_cap": _lim(None, None),
        "rolling_24h_neurons_cap": _lim(None, None),
        "daily_usd_cap": _lim(0.25, "worker/ledger.py:27 (CAPS['openrouter_paid']['usd'] = 0.25)"),
    },
}


def _pool_base(pool: str) -> dict[str, dict[str, Any]]:
    base = {
        "context_tokens": _lim(None, None),
        "max_output_tokens": _lim(None, None),
        "default_max_tokens": _lim(None, None),
        "timeout_s": _TIMEOUT_LIM,
        "daily_calls_cap": _lim(None, None),
        "daily_neurons_cap": _lim(None, None),
        "rolling_24h_neurons_cap": _lim(None, None),
        "daily_usd_cap": _lim(None, None),
        "truncation_evidence": _lim(None, None),
    }
    if pool in POOL_CAPS:
        base.update({k: dict(v) for k, v in POOL_CAPS[pool].items()})
    return base


DECLARED_LIMITS: dict[tuple[str, str], dict[str, dict[str, Any]]] = {
    ("anthropic", "claude-haiku-5-5"): {
        **_pool_base("anthropic"),
        "default_max_tokens": _lim(2000, "router/engines.py:213 (anthropic_call default max_tokens=2000)"),
    },
    ("anthropic", "claude-sonnet-5-5"): {
        **_pool_base("anthropic"),
        "default_max_tokens": _lim(2000, "router/engines.py:213 (anthropic_call default max_tokens=2000)"),
    },
    ("cloudflare", "@cf/openai/gpt-oss-120b"): {
        **_pool_base("cloudflare"),
        "default_max_tokens": _lim(6000, "router/slots.py:53 (slots.call cloudflare max_tokens=6000)"),
    },
    ("groq", "openai/gpt-oss-120b"): {
        **_pool_base("groq"),
        "default_max_tokens": _lim(16000, "router/slots.py:54 (slots.call compat_call max_tokens=16000)"),
    },
    ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"): {
        **_pool_base("nvidia"),
        "default_max_tokens": _lim(16000, "router/slots.py:47,54 (NIM reasoning models get max_tokens=16000)"),
        "truncation_evidence": _lim(
            "cut off (finish_reason='length') at max_tokens=16000; no answer at max_tokens=4000",
            "router/engines.py:175 & router/review/p5-20261119/prompt.md:312 (P5, 2026-11-19); router/slots.py:47 (R1)",
        ),
    },
    ("openrouter", "nvidia/nemotron-3.5-super-vl:free"): {
        **_pool_base("openrouter"),
        "default_max_tokens": _lim(8000, "router/slots.py:53 (slots.call openrouter max_tokens=8000)"),
    },
    ("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017"): {
        **_pool_base("openrouter_paid"),
        "default_max_tokens": _lim(12000, "router/slots.py:50 (slots.call openrouter_paid max_tokens=12000, effort='low')"),
        "truncation_evidence": _lim(
            "spent all 8,000 tokens reasoning on code jobs before effort='low' + max_tokens=12000",
            "router/engines.py:267 & router/slots.py:49 (2026-11-20)",
        ),
    },
    ("openrouter_paid", "z-ai/glm-5.3-flash"): {
        **_pool_base("openrouter_paid"),
        "default_max_tokens": _lim(12000, "router/slots.py:50 (slots.call openrouter_paid max_tokens=12000, effort='low')"),
        "truncation_evidence": _lim(
            "spent all 8,000 tokens reasoning on code jobs before effort='low' + max_tokens=12000",
            "router/engines.py:267 & router/slots.py:49 (2026-11-20)",
        ),
    },
}


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return (low, high) Wilson score interval for k successes in n trials."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid counts for Wilson interval: k={k}, n={n}")
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def _extract_latency(rec: dict[str, Any]) -> float | None:
    for key in ("latency_s", "elapsed_s", "elapsed"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            return float(val)
    return None


def _extract_prompt_chars(rec: dict[str, Any]) -> int | None:
    val = rec.get("prompt_chars")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
        return int(val)
    usage = rec.get("usage")
    if isinstance(usage, dict):
        uval = usage.get("prompt_chars")
        if isinstance(uval, (int, float)) and not isinstance(uval, bool) and uval >= 0:
            return int(uval)
    return None


def _is_truncated(rec: dict[str, Any]) -> bool:
    return (
        rec.get("finish_reason") == "length"
        or rec.get("finish") == "length"
        or rec.get("truncated") is True
    )


def _normalize_paths(jsonl_paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]]) -> list[Path]:
    if isinstance(jsonl_paths, (str, os.PathLike)):
        return [Path(jsonl_paths)]
    return [Path(p) for p in jsonl_paths]


def measure_calls(
    jsonl_paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> dict[str, Any]:
    """Parse calls.jsonl files and aggregate measured outcomes per (pool, model)."""
    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    skipped = 0

    for path in _normalize_paths(jsonl_paths):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    skipped += 1
                    continue
                if not isinstance(rec, dict):
                    skipped += 1
                    continue
                pool = rec.get("engine") or rec.get("pool")
                model = rec.get("model")
                if not isinstance(pool, str) or not pool or not isinstance(model, str) or not model:
                    skipped += 1
                    continue

                b = buckets.setdefault(
                    (pool, model),
                    {
                        "calls": 0,
                        "ok": 0,
                        "errors": 0,
                        "latencies": [],
                        "max_prompt_chars_ok": None,
                        "truncations": 0,
                        "error_codes": {},
                    },
                )
                b["calls"] += 1
                is_ok = bool(rec.get("ok"))
                if is_ok:
                    b["ok"] += 1
                    pchars = _extract_prompt_chars(rec)
                    if pchars is not None:
                        prev = b["max_prompt_chars_ok"]
                        b["max_prompt_chars_ok"] = pchars if prev is None else max(prev, pchars)
                else:
                    b["errors"] += 1
                    status = rec.get("status")
                    code_key = str(status) if status is not None else "unknown"
                    b["error_codes"][code_key] = b["error_codes"].get(code_key, 0) + 1

                if _is_truncated(rec):
                    b["truncations"] += 1

                lat = _extract_latency(rec)
                if lat is not None:
                    b["latencies"].append(lat)

    by_worker: dict[tuple[str, str], dict[str, Any]] = {}
    for key in sorted(buckets):
        b = buckets[key]
        calls = b["calls"]
        ok = b["ok"]
        lats = sorted(b["latencies"])
        ci_lo, ci_hi = wilson_interval(ok, calls)
        by_worker[key] = {
            "calls": calls,
            "ok": ok,
            "errors": b["errors"],
            "ok_rate": round(ok / calls, 6) if calls else 0.0,
            "ok_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
            "latency_p50_s": round(_percentile(lats, 50.0), 4) if lats else None,
            "latency_p95_s": round(_percentile(lats, 95.0), 4) if lats else None,
            "max_prompt_chars_ok": b["max_prompt_chars_ok"],
            "truncations": b["truncations"],
            "error_codes": dict(sorted(b["error_codes"].items())),
        }

    return {"by_worker": by_worker, "skipped": skipped}


def _empty_measured() -> dict[str, Any]:
    lo, hi = wilson_interval(0, 0)
    return {
        "calls": 0,
        "ok": 0,
        "errors": 0,
        "ok_rate": 0.0,
        "ok_ci95": [lo, hi],
        "latency_p50_s": None,
        "latency_p95_s": None,
        "max_prompt_chars_ok": None,
        "truncations": 0,
        "error_codes": {},
    }


def build_cards(
    jsonl_paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]] = (),
    declared: dict[tuple[str, str], dict[str, dict[str, Any]]] = DECLARED_LIMITS,
) -> dict[str, Any]:
    """Merge declared sourced limits (inheriting pool caps) and measured outcomes."""
    measured = measure_calls(jsonl_paths) if jsonl_paths else {"by_worker": {}, "skipped": 0}
    by_worker = measured["by_worker"]
    all_keys = sorted(set(declared.keys()) | set(by_worker.keys()))

    cards = []
    for pool, model in all_keys:
        decl = _pool_base(pool)
        if (pool, model) in declared:
            decl.update({k: dict(v) for k, v in declared[(pool, model)].items()})
        meas = by_worker.get((pool, model), _empty_measured())
        cards.append(
            {
                "pool": pool,
                "model": model,
                "declared": {k: dict(v) for k, v in sorted(decl.items())},
                "measured": meas,
                "measured_safe_prompt_chars": meas["max_prompt_chars_ok"],
            }
        )

    return {"cards": cards, "skipped": measured["skipped"]}


def _check_context_limit(
    prompt_chars: int,
    max_tokens: int,
    context_tokens: int,
    source: str,
) -> str | None:
    if isinstance(context_tokens, bool) or context_tokens < 0:
        raise ValueError(f"negative context_tokens not allowed: {context_tokens}")
    fn = getattr(_engines, "fits_context", None) if _engines is not None else None
    if callable(fn):
        # K180 contract: fits_context returns None when request fits, or reason str when exceeded.
        reason = fn(prompt_chars, max_tokens, context_tokens)
        if reason is None:
            return None
        return reason if source in reason else f"{reason} (source: {source})"
    est_tokens = (prompt_chars + 2) // 3 + max_tokens
    if est_tokens > context_tokens:
        return (
            f"estimated {est_tokens} tokens (prompt_chars={prompt_chars}, max_tokens={max_tokens}) "
            f"exceeds declared context_tokens {context_tokens} (source: {source})"
        )
    return None


def check_request(card: dict[str, Any], prompt_chars: int, max_tokens: int) -> str | None:
    """Pure pre-call check against declared context_tokens and max_output_tokens.

    Returns None when allowed, or a concise reason string citing numbers and source.
    """
    if isinstance(prompt_chars, bool) or isinstance(max_tokens, bool):
        raise ValueError("prompt_chars and max_tokens must be non-negative integers")
    if prompt_chars < 0 or max_tokens < 0:
        raise ValueError(f"negative input not allowed: prompt_chars={prompt_chars}, max_tokens={max_tokens}")

    declared = card.get("declared", {}) if isinstance(card, dict) else {}

    out_lim = declared.get("max_output_tokens") or {}
    out_val = out_lim.get("value")
    if out_val is not None:
        if isinstance(out_val, bool) or out_val < 0:
            raise ValueError(f"negative max_output_tokens not allowed: {out_val}")
        if max_tokens > out_val:
            src = out_lim.get("source") or "unsourced"
            return f"max_tokens {max_tokens} exceeds declared max_output_tokens {out_val} (source: {src})"

    ctx_lim = declared.get("context_tokens") or {}
    ctx_val = ctx_lim.get("value")
    if ctx_val is not None:
        src = ctx_lim.get("source") or "unsourced"
        return _check_context_limit(prompt_chars, max_tokens, ctx_val, src)

    return None


def format_summary(bundle: dict[str, Any]) -> str:
    """Format a human-readable summary table of worker cards."""
    lines = [
        f"Worker cards ({len(bundle['cards'])} workers, skipped={bundle['skipped']}):",
    ]
    for c in bundle["cards"]:
        m = c["measured"]
        d = c["declared"]
        out_tok = (d.get("max_output_tokens") or {}).get("value")
        ctx_tok = (d.get("context_tokens") or {}).get("value")
        cap_calls = (d.get("daily_calls_cap") or {}).get("value")
        ci = f"[{m['ok_ci95'][0]:.2f}, {m['ok_ci95'][1]:.2f}]"
        p50 = f"{m['latency_p50_s']:.2f}s" if m["latency_p50_s"] is not None else "-"
        p95 = f"{m['latency_p95_s']:.2f}s" if m["latency_p95_s"] is not None else "-"
        lines.append(
            f"- {c['pool']}:{c['model']} | "
            f"calls={m['calls']} ok={m['ok']} rate={m['ok_rate']:.2f} ci95={ci} | "
            f"p50={p50} p95={p95} trunc={m['truncations']} | "
            f"ctx={ctx_tok} max_out={out_tok} day_cap={cap_calls}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and inspect worker cards.")
    parser.add_argument("jsonl_paths", nargs="*", help="Optional calls.jsonl files to aggregate.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")
    args = parser.parse_args(argv)

    bundle = build_cards(args.jsonl_paths)
    if args.as_json:
        print(json.dumps(bundle, indent=2, sort_keys=True))
    else:
        print(format_summary(bundle))
    return 0


if __name__ == "__main__":
    sys.exit(main())
