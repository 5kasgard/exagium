"""Experiment K324: how many top arXiv papers yield a results section via the fulltext helper."""
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "worker"))
import fulltext  # noqa: E402

PLAN = (
    "Fetch the arXiv HTML for 20 hardcoded ML paper ids with results tables, using worker/fulltext.py only. "
    "Count how many fetched papers yield a non-empty results section, and the numeric table rows in each. "
    "Holds when at least 10 papers are fetched and at least half of those yield a results section; "
    "invalid when fewer than 10 are fetched; otherwise fails."
)

IDS = [
    "1706.03762", "1810.04805", "2005.14165", "1512.03385", "1409.0473",
    "1412.6980", "1409.1556", "1406.2661", "1502.03167", "1409.3215",
    "2010.11929", "1312.6114", "2103.00020", "2302.13971", "2303.08774",
    "1607.06450", "1608.06993", "1704.04861", "1905.11946", "2005.11401",
]
ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr\s*>", re.I | re.S)


def _fetch(arxiv_id):
    req = urllib.request.Request(fulltext.arxiv_html_url(arxiv_id), headers={"User-Agent": "experiment/K324"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:
        return None


def run():
    papers = []
    for pid in IDS:
        html = _fetch(pid)
        if html is None:
            papers.append({"id": pid, "fetched": False, "yes": False, "chars": 0, "rows": 0})
            continue
        text = fulltext.results_text(html, 20000)
        rows = sum(1 for m in ROW.finditer(html) if re.search(r"\d", m.group(1)))
        papers.append({"id": pid, "fetched": True, "yes": bool(text), "chars": len(text), "rows": rows})
    return {"papers": papers}


def rule(result):
    papers = result.get("papers") if isinstance(result, dict) else None
    if not isinstance(papers, list):
        return {"verdict": "invalid", "why": "no papers list"}
    fetched = sum(1 for p in papers if p.get("fetched"))
    yielded = sum(1 for p in papers if p.get("fetched") and p.get("yes"))
    if fetched < 10:
        return {"verdict": "invalid", "why": f"only {fetched} papers fetched (need at least 10)"}
    if yielded * 2 >= fetched:
        return {"verdict": "holds", "why": f"{yielded} of {fetched} fetched papers yield a results section"}
    return {"verdict": "fails", "why": f"only {yielded} of {fetched} fetched papers yield a results section"}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
