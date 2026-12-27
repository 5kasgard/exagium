"""K553: static check that the record writers use the keys a Claude-tokens-per-finding helper needs.

Reads worker/source_ledger.py and router/engines.py as text (no network, no import side effects) and
reports where each key appears, so a tokens-per-finding helper can rely on them being written.
"""
import os

PLAN = ("Static text/AST read of worker/source_ledger.py and router/engines.py (no network): do the record "
        "writers use the keys 'engine', 'model', 'usd', 'accepted' and the usage fields 'prompt_tokens' and "
        "'completion_tokens'? run() returns {'found': {key: [file, line]}, 'missing': [keys]}; rule() holds only "
        "when no key is missing, else fails naming the missing keys.")

KEYS = ("engine", "model", "usd", "accepted", "prompt_tokens", "completion_tokens")
FILES = ("worker/source_ledger.py", "router/engines.py")


def run():
    found, missing = {}, []
    for key in KEYS:
        for path in FILES:
            full = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
            with open(full, encoding="utf-8") as f:
                for n, line in enumerate(f, 1):
                    if key in line:
                        found[key] = [path, n]
                        break
        if key not in found:
            missing.append(key)
    return {"found": found, "missing": missing}


def rule(r):
    missing = r.get("missing", [])
    if not missing:
        return {"verdict": "holds", "why": "all keys used: " + ", ".join(f"{k} at {v[0]}:{v[1]}" for k, v in sorted(r["found"].items()))}
    return {"verdict": "fails", "why": "keys not written by the record writers: " + ", ".join(missing)}
