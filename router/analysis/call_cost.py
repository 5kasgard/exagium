"""Pure parser of one call-log line into a per-call cost record (K182). Standard library only.

The line is one JSON record as written by router/engines.py:log_usage, which keeps
{"t", "engine", "model", "ok", "status", "latency_s", "usage"}. `usage` may carry
prompt_tokens, completion_tokens, total_tokens and (for priced pools) cost.
"""
import json


def parse_call_line(line):
    """One JSON line -> {pool, model, input_tokens, output_tokens, cost, attempt}.

    cost is None when the line carries no cost; attempt is None when the line
    carries no attempt id. Returns None for blank or non-JSON lines.
    """
    if not isinstance(line, str) or not line.strip():
        return None
    try:
        rec = json.loads(line)
    except ValueError:
        return None
    if not isinstance(rec, dict):
        return None
    usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}
    return {
        "pool": rec.get("engine"),
        "model": rec.get("model"),
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "cost": usage.get("cost"),
        "attempt": rec.get("attempt"),
    }
