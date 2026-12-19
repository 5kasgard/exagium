"""Experiment fulltext_reach: how many real arXiv papers return a results section (worker/fulltext.py helpers)."""
import os, sys, urllib.error, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDS = ["1706.03762", "1810.04805", "2005.14165", "1512.03385",
       "2107.03374", "1409.1556", "1502.03167", "1412.6980"]
PLAN = ("For 8 well-known arXiv papers with results tables (1706.03762, 1810.04805, 2005.14165, 1512.03385, "
        "2107.03374, 1409.1556, 1502.03167, 1412.6980), fetch the arXiv HTML page and check that worker/fulltext.py "
        "extracts a non-empty results section from it. Rule, fixed before the run: holds if at least 6 of 8 return "
        "one; fails if fewer than 6; invalid if the network is unreachable for all 8.")


def run():
    sys.path.insert(0, os.path.join(ROOT, "worker"))
    import fulltext as F
    papers = []
    for i in IDS:
        status, html = None, ""
        try:
            req = urllib.request.Request(F.arxiv_html_url(i), headers={"User-Agent": "fulltext-reach-experiment"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = resp.status
                html = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            status = e.code
        except Exception:
            status = None
        papers.append({"id": i, "http_status": status, "results_chars": len(F.results_text(html, 200000))})
    return {"papers": papers}


def rule(r):
    papers = r.get("papers") if isinstance(r, dict) else None
    if not isinstance(papers, list) or not papers:
        return {"verdict": "invalid", "why": "no papers in result"}
    if all(p.get("http_status") is None for p in papers):
        return {"verdict": "invalid", "why": f"network unreachable for all {len(papers)} papers"}
    hits = sum(1 for p in papers if p.get("results_chars", 0) > 0)
    return {"verdict": "holds" if hits >= 6 else "fails",
            "why": f"{hits} of {len(papers)} papers return a results section (need 6)"}
