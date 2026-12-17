"""Experiment: how many top arXiv sources yield a results section."""
import os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worker"))
from fulltext import arxiv_html_url, results_text  # noqa: E402
from research_job import get  # noqa: E402

PLAN = ("Fetch about 30 fixed arXiv HTML pages, extract each results section with worker/fulltext.py, "
        "and count papers whose results text is at least 500 characters. rule: holds if at least 60% qualify, "
        "fails if fewer, invalid if fewer than 20 papers were fetched.")

ARXIV_IDS = [
    "2301.08727", "2302.07842", "2303.08774", "2305.06100", "2305.10601", "2306.00083",
    "2306.15647", "2307.09288", "2308.08734", "2310.06825", "2311.00754", "2401.06231",
    "2402.19427", "2403.04618", "2403.13271", "2404.12251", "2405.06624", "2406.07544",
    "2406.11827", "2407.06676", "2407.12770", "2408.00118", "2408.15240", "2409.07483",
    "2410.01954", "2410.11837",
]


def run() -> dict:
    fetched, qualifying, lengths = 0, 0, []
    for arxiv_id in ARXIV_IDS:
        try:
            resp = get(arxiv_html_url(arxiv_id), as_json=False)
        except Exception:
            continue
        if not resp.ok:
            continue
        fetched += 1
        n = len(results_text(resp.text, max_chars=10000))
        if n:
            lengths.append(n)
        if n >= 500:
            qualifying += 1
    median = int(statistics.median(lengths)) if lengths else 0
    return {"fetched": fetched, "qualifying": qualifying, "median_length": median}


def rule(result: dict) -> str:
    fetched = result.get("fetched", 0)
    if fetched < 20:
        return "invalid"
    return "holds" if result.get("qualifying", 0) * 100 >= fetched * 60 else "fails"
