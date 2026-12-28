"""K567: which keys does the Claude spend record use? Read two sources as text, no imports of them."""
import ast
from pathlib import Path

PLAN = ("Read worker/source_ledger.py and router/engines.py as text, parse each with ast, and collect every string "
        "constant with its line number. Check that the literals engine, anthropic, prompt_tokens and completion_tokens "
        "each occur in both files. Pass rule: all four occur in router/engines.py and worker/source_ledger.py; fails if "
        "any is missing from both; invalid if a file is unreadable. run() returns {key: {file: [line numbers]}}.")

FILES = ("worker/source_ledger.py", "router/engines.py")
KEYS = ("engine", "anthropic", "prompt_tokens", "completion_tokens")


def _string_constants(path):
    """{constant text: [line numbers]} for every string literal in one file, or None when unreadable."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.setdefault(node.value, []).append(node.lineno)
    return out


def run():
    root = Path(__file__).resolve().parents[1]
    read = {rel: _string_constants(root / rel) for rel in FILES}   # every file is read; no early stop
    result, missing = {}, []
    for k in KEYS:   # key-centric: {key: {file: [line numbers]}}
        result[k] = {rel: sorted(read[rel].get(k, [])) for rel in FILES}
        for rel in FILES:
            if read[rel] is None:
                missing.append(rel + " (unreadable)")
            elif not result[k][rel]:
                missing.append(k + " not in " + rel)
    result["missing"] = missing
    return result


def rule(result):
    if not isinstance(result, dict) or not isinstance(result.get("missing"), list):
        return {"verdict": "invalid", "why": "result is not the dict run() returns"}
    if any("unreadable" in m for m in result["missing"]):
        return {"verdict": "invalid", "why": "a source file could not be read: " + "; ".join(result["missing"])}
    if result["missing"]:
        return {"verdict": "fails", "why": "record keys missing: " + "; ".join(sorted(result["missing"]))}
    return {"verdict": "holds", "why": "engine, anthropic, prompt_tokens and completion_tokens appear as string "
                                       "literals in both " + " and ".join(FILES)}
