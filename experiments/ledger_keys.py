"""K553: static check that the record writers a Claude-tokens-per-finding helper would read use the keys it needs.
No network: worker/source_ledger.py and router/engines.py are read as text and parsed, and each wanted key is
looked for as a string constant, so the helper can rely on those names existing where records are written."""
import ast, os

PLAN = ("Read worker/source_ledger.py and router/engines.py as text (no network) and check, by ast search for "
        "string constants, that the record writers use the keys 'engine', 'model', 'usd', 'accepted' and the usage "
        "fields 'prompt_tokens' and 'completion_tokens' a Claude-tokens-per-finding helper would read. run() "
        "returns the file and line where each key was found, or lists it as missing; rule() holds only when none "
        "is missing.")

KEYS = ("engine", "model", "usd", "accepted", "prompt_tokens", "completion_tokens")
FILES = ("worker/source_ledger.py", "router/engines.py")


def run():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    found, missing = {}, []
    for key in KEYS:
        hits = []
        for rel in FILES:
            with open(os.path.join(root, rel), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and node.value == key:
                    hits.append([rel, node.lineno])
        if hits:
            found[key] = hits[0]
        else:
            missing.append(key)
    return {"found": found, "missing": missing}


def rule(r):
    if not isinstance(r, dict) or "found" not in r or "missing" not in r:
        return {"verdict": "invalid", "why": "run() did not return a dict with 'found' and 'missing'"}
    if r["missing"]:
        return {"verdict": "fails", "why": "keys no record writer in " + ", ".join(FILES) + " uses: " + ", ".join(r["missing"])}
    return {"verdict": "holds", "why": "all of " + ", ".join(KEYS) + " appear in worker/source_ledger.py or router/engines.py"}
