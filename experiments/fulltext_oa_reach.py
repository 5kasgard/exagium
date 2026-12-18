"""Experiment fulltext_oa_reach: how many pinned arXiv papers return a results section."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "worker")]
from worker.fulltext import arxiv_html_url, results_text  # noqa: E402

PLAN = (
    "Measure how many of 10 pinned arXiv paper ids return a results section, using only the "
    "existing worker/fulltext.py helpers (arxiv_html_url, results_text) and a fetch function passed in by the caller."
)

PINNED_IDS = [
    "1706.03762", "1810.04805", "1907.11692", "2005.14165", "2106.09685",
    "2203.02155", "2303.08774", "2305.10601", "2402.19157", "2405.14831",
]


def run(fetch=None):
    """fetch(url) -> html string or None. With no fetch helper, every paper is html_ok False."""
    papers, reached = [], 0
    for arxiv_id in PINNED_IDS:
        html = fetch(arxiv_html_url(arxiv_id)) if fetch else None
        chars = len(results_text(html, 10000)) if html else 0
        if chars:
            reached += 1
        papers.append({"id": arxiv_id, "html_ok": html is not None, "results_chars": chars})
    return {"papers": papers, "reached": reached, "n": 10}


def rule(result):
    if not isinstance(result, dict) or result.get("n") != 10:
        return "invalid"
    if not any(p.get("html_ok") for p in result.get("papers", [])):
        return "invalid"
    return "holds" if result.get("reached", 0) >= 7 else "fails"
