"""Stage 1 of the repo sweep (P26, 2026-12-11): one card per module, by script only (nothing is run or imported).

python3 -I inventory.py OUT.jsonl NAME=PATH_OR_ZIP ...
A card: repo, path, lang, lines, doc (first 400 chars of the module docstring or leading comment), defs (top-level
names), tested (a test file in the same repo names the module).
"""
import ast, json, os, re, sys, zipfile

LANGS = {".py": "py", ".js": "js", ".ts": "ts", ".rs": "rs", ".mjs": "js", ".c": "c", ".h": "c"}
SKIP = re.compile(r"(^|/)(\.git|node_modules|__pycache__|dist|build|vendor|\.venv)(/|$)")


def files(src):
    if src.endswith(".zip"):
        z = zipfile.ZipFile(src)
        for n in z.namelist():
            if os.path.splitext(n)[1] in LANGS and not SKIP.search(n):
                yield n, z.read(n).decode("utf-8", "replace")
    else:
        for root, ds, ns in os.walk(src):
            for n in ns:
                p = os.path.relpath(os.path.join(root, n), src).replace(os.sep, "/")
                if os.path.splitext(n)[1] in LANGS and not SKIP.search(p):
                    yield p, open(os.path.join(root, n), encoding="utf-8", errors="replace").read()


def card(repo, path, text):
    lang = LANGS[os.path.splitext(path)[1]]
    doc, defs = "", []
    if lang == "py":
        try:
            t = ast.parse(text)
            doc = ast.get_docstring(t) or ""
            defs = [n.name for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))]
        except (SyntaxError, ValueError):
            doc = "(does not parse)"
    else:
        m = re.match(r"\s*((?://[^\n]*\n\s*)+|/\*.*?\*/)", text, re.S)
        doc = re.sub(r"^\s*(//|/\*+|\*/?)\s?", "", m.group(1), flags=re.M).strip() if m else ""
        defs = re.findall(r"^(?:export\s+)?(?:async\s+)?(?:function|class|const|pub fn|fn|struct|enum|trait)\s+(\w+)", text, re.M)
    return {"repo": repo, "path": path, "lang": lang, "lines": text.count("\n") + 1, "doc": " ".join(doc.split())[:400],
            "defs": defs[:15], "n_defs": len(defs)}


def main(out, specs):
    cards = []
    for spec in specs:
        name, src = spec.split("=", 1)
        fs = list(files(src))
        tests = "\n".join(t for p, t in fs if re.search(r"(^|/)(test_|tests?/)|(_test|\.test|\.spec)\.", p))
        for p, t in fs:
            c = card(name, p, t)
            stem = os.path.splitext(os.path.basename(p))[0]
            c["is_test"] = bool(re.search(r"(^|/)(test_|tests?/)|(_test|\.test|\.spec)\.", p))
            c["tested"] = (not c["is_test"]) and bool(re.search(r"\b" + re.escape(stem) + r"\b", tests))
            cards.append(c)
    with open(out, "w") as f:
        for c in cards:
            f.write(json.dumps(c) + "\n")
    import collections
    by = collections.Counter((c["repo"], c["is_test"]) for c in cards)
    for r in sorted({c["repo"] for c in cards}):
        mods = [c for c in cards if c["repo"] == r and not c["is_test"]]
        print(f"{r}: {len(mods)} modules ({sum(c['lines'] for c in mods)} lines), {by[(r, True)]} test files, "
              f"{sum(c['tested'] for c in mods)} modules named by a test, {sum(bool(c['doc']) for c in mods)} with a doc")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
