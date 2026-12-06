# Worker Cards (`router/workers`)

Stdlib-only worker capability cards (queue item **P20a**), combining:
1. **Declared limits** (`DECLARED_LIMITS`) keyed by `(pool, model)`, where every non-`None` value cites its exact repository source and unknown/unsourced limits remain `None`.
2. **Measured outcomes** (`measure_calls`) aggregated from `calls.jsonl` logs with Wilson 95% confidence intervals (`wilson_interval`), latency percentiles (`p50`/`p95`), truncation counts (`finish_reason == "length"` / `truncated`), `max_prompt_chars_ok`, and HTTP status error breakdowns.
3. **Pre-call check** (`check_request`) validating `max_output_tokens` and `context_tokens` (using `router.engines.fits_context` when available, otherwise the K180 formula `(prompt_chars + 2) // 3 + max_tokens <= context_tokens`).

## Card Schema

`build_cards(jsonl_paths=(), declared=DECLARED_LIMITS)` returns `{"cards": [...], "skipped": int}`:

```json
{
  "pool": "nvidia",
  "model": "nvidia/nemotron-3-ultra-550b-a55b",
  "declared": {
    "context_tokens": {"value": null, "source": null},
    "max_output_tokens": {"value": null, "source": null},
    "default_max_tokens": {"value": 16000, "source": "router/slots.py:47,54 (...)"},
    "timeout_s": {"value": 180, "source": "router/engines.py:19 (TIMEOUT = 180)"},
    "daily_calls_cap": {"value": 1000, "source": "worker/ledger.py:25 (...)"},
    "daily_neurons_cap": {"value": null, "source": null},
    "rolling_24h_neurons_cap": {"value": null, "source": null},
    "daily_usd_cap": {"value": null, "source": null},
    "truncation_evidence": {"value": "...", "source": "..."}
  },
  "measured": {
    "calls": 0,
    "ok": 0,
    "errors": 0,
    "ok_rate": 0.0,
    "ok_ci95": [0.0, 1.0],
    "latency_p50_s": null,
    "latency_p95_s": null,
    "max_prompt_chars_ok": null,
    "truncations": 0,
    "error_codes": {}
  },
  "measured_safe_prompt_chars": null
}
```

## Sources

- `worker/ledger.py` (`CAPS`, `ROLLING_NEURONS`)
- `router/engines.py` (`TIMEOUT`, `anthropic_call` default, `finish_reason="length"` P5 note, `reasoning`)
- `router/slots.py` (`SLOTS`, per-pool `max_tokens` defaults, R1 release test note)
- `router/review/p5-20261119/prompt.md` (P5 2026-11-19 Nemotron `max_tokens=16000` run)

## CLI

```bash
python3 -I router/workers/cards.py [calls.jsonl ...]
python3 -I router/workers/cards.py --json [calls.jsonl ...]
```

## Integration Note

Wiring `check_request()` into `router/engines.py:call()` follows PR #389 (`K180`), which owns `router/engines.py` and `router/test_router.py`.
