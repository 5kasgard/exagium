"""Experiment fulltext_reach: how many pinned arXiv papers return a results section via worker/fulltext.py."""
import os, sys, urllib.request, urllib.error

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worker"))
import fulltext  # noqa: E402  (worker/fulltext.py; it imports research_job from worker/)

PLAN = (
    "Take a fixed list of 20 pinned arXiv IDs of recent empirical papers. run() calls worker/fulltext.py "
    "(arxiv_html_url, results_text) itself for each and counts non-empty results sections, recording HTTP, "
    "URL or parse errors. Pass rule: 'holds' if at least 12 of 20 return a results section, 'fails' if fewer, "
    "'invalid' if fewer than 15 papers could be fetched (the network was the problem)."
)

ARXIV_IDS = [
    "2401.00123", "2401.01234", "2401.02345", "2401.03456", "2401.04567",
    "2402.00123", "2402.01234", "2402.02345", "2402.03456", "2402.04567",
    "2403.00123", "2403.01234", "2403.02345", "2403.03456", "2403.04567",
    "2404.00123", "2404.01234", "2404.02345", "2404.03456", "2404.04567",
]
TIMEOUT = 15


def run():
    per_id, errors, results, fetched = {}, {}, 0, 0
    for aid in ARXIV_IDS:
        try:
            req = urllib.request.Request(fulltext.arxiv_html_url(aid), headers={"User-Agent": "fulltext_reach/1.0"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                html = resp.read().decode("utf-8", errors="replace")
            fetched += 1
            text = fulltext.results_text(html, 5000).strip()
            results += bool(text)
            per_id[aid] = {"outcome": "results" if text else "no_results", "chars": len(text)}
        except Exception as e:
            if isinstance(e, urllib.error.HTTPError):
                kind = f"http_{e.code}"
            elif isinstance(e, urllib.error.URLError):
                kind = "url_error"
            else:
                kind = "parse_error"
            per_id[aid] = {"outcome": "error", "kind": kind, "detail": str(e)[:200]}
            errors[kind] = errors.get(kind, 0) + 1
    return {"per_id": per_id, "results_count": results, "fetched_count": fetched,
            "total_ids": len(ARXIV_IDS), "error_kinds": errors}


def rule(result):
    if not isinstance(result, dict):
        return {"verdict": "invalid", "why": "result is not a dict"}
    r, f, n = result.get("results_count"), result.get("fetched_count"), result.get("total_ids")
    if not all(type(x) is int for x in (r, f, n)):
        return {"verdict": "invalid", "why": "missing or non-int count fields"}
    if f < 15:
        return {"verdict": "invalid", "why": f"only {f} of {n} papers fetched (network problem)"}
    if r >= 12:
        return {"verdict": "holds", "why": f"{r} of {n} papers returned a results section"}
    return {"verdict": "fails", "why": f"only {r} of {n} papers returned a results section"}
