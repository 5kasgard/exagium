"""Workflow code references: for each workflow file, where its name or stem appears in code and config outside
.github/workflows, and its trigger keys. Grep only: no network, no secrets."""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WF = os.path.join(ROOT, ".github", "workflows")
DISPATCH = os.path.join("fabric", "act", "discord.js")   # dispatch list: scanned explicitly, and any discord.js too

PLAN = """For every .github/workflows/*.yml file, count references to its file name and stem in code and config outside
.github/workflows (*.py, *.toml, discord.js; *.md skipped), and record its trigger keys (on:). No network, no secrets.
Holds when every workflow has a refs list and the count matches the number of workflow files found."""


def _triggers(text):
    keys, on = [], False
    for line in text.splitlines():
        if re.match(r"^(on|'on'|\"on\"):", line):
            on = True
            rest = line.split(":", 1)[1].strip()
            if rest:
                return [k.strip() for k in rest.strip("[]").split(",") if k.strip()]
        elif on and line and not line.startswith((" ", "#")):
            break
        elif on:
            m = re.match(r"^  ([A-Za-z_]+):", line)
            if m:
                keys.append(m.group(1))
    return keys


def _sources():
    wf_rel = os.path.join(".github", "workflows")
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d != ".git" and os.path.relpath(os.path.join(dp, d), ROOT) != wf_rel]
        for f in fns:
            if f.endswith((".py", ".toml")) or f == "discord.js" or os.path.relpath(os.path.join(dp, f), ROOT) == DISPATCH:
                yield os.path.join(dp, f)


def run():
    if not os.path.isdir(WF):
        return {"workflows": {}, "count": 0}
    names = sorted(f for f in os.listdir(WF) if f.endswith(".yml"))
    texts = {}
    for p in _sources():
        with open(p, encoding="utf-8", errors="replace") as fh:
            texts[os.path.relpath(p, ROOT)] = fh.read()
    out = {}
    for n in names:
        pats = [re.compile(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])") for s in (n, n[:-4])]
        refs = sorted(p for p, t in texts.items() if any(pt.search(t) for pt in pats))
        with open(os.path.join(WF, n), encoding="utf-8", errors="replace") as fh:
            out[n] = {"refs": refs, "triggers": _triggers(fh.read())}
    return {"workflows": out, "count": len(out)}


def rule(result):
    wf = result.get("workflows") if isinstance(result, dict) else None
    if not isinstance(wf, dict) or not wf:
        return {"verdict": "invalid", "why": "no workflow files found (.github/workflows missing or empty)"}
    bad = [n for n, e in wf.items() if not isinstance(e, dict) or not isinstance(e.get("refs"), list)]
    if bad or result.get("count") != len(wf):
        return {"verdict": "fails", "why": f"no refs list for {bad} or count {result.get('count')!r} != {len(wf)}"}
    return {"verdict": "holds", "why": f"{len(wf)} workflow files, each with a refs list"}
