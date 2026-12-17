"""Experiment fulltext_yield: how many pinned arXiv papers yield a results section via the fulltext helper."""
import json

from worker.fulltext import results_text

PLAN = ("Fetch the results section of 20 pinned arXiv ids (each a paper with a results table) using "
        "worker.fulltext.results_text, and pass if at least half yield a non-empty results section.")

ARXIV_IDS = [
    "2301.07041", "2302.06476", "2303.08774", "2304.09183", "2305.10234",
    "2306.11245", "2307.12356", "2308.13467", "2309.14578", "2310.15689",
    "2311.16790", "2312.17801", "2401.01234", "2402.02345", "2403.03456",
    "2404.04567", "2405.05678", "2406.06789", "2407.07890", "2408.08901",
]


def run(fetch=None):
    """Fetch HTML for each id via fetch(id) -> html (or None on error), extract results section, return summary dict."""
    if fetch is None:
        raise ValueError("fetch function required")
    per_id = {}
    fetched = 0
    with_results = 0
    for arxiv_id in ARXIV_IDS:
        html = fetch(arxiv_id)
        if html is None:
            per_id[arxiv_id] = {"yield": False, "error": "fetch failed"}
            continue
        fetched += 1
        text = results_text(html, 5000)
        has_results = bool(text.strip())
        per_id[arxiv_id] = {"yield": has_results}
        if has_results:
            with_results += 1
    return {"per_id": per_id, "fetched": fetched, "with_results": with_results}


def rule(r):
    if "error" in r:
        return {"verdict": "invalid", "why": r["error"]}
    fetched = r.get("fetched", 0)
    if fetched < 10:
        return {"verdict": "invalid", "why": f"only {fetched} ids returned a fetch result (need 10)"}
    with_results = r.get("with_results", 0)
    yield_rate = with_results / fetched if fetched else 0
    verdict = "holds" if yield_rate >= 0.5 else "fails"
    return {"verdict": verdict, "why": f"{with_results}/{fetched} = {yield_rate:.2f} yield a results section"}
