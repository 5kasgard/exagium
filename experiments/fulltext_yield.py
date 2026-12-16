"""Experiment K319: how many top arXiv sources yield a results section (fetch arXiv HTML, extract results text)."""
import os, statistics, sys, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worker"))
import fulltext  # noqa: E402

PLAN = ("PLAN: fetch about 30 hard-coded arXiv HTML pages with worker/fulltext.py, count how many yield a non-empty "
        "results section and how many results-section characters they carry; rule holds when at least 60% of fetched "
        "papers have a results section of at least 500 characters.")

IDS = [
    "1706.03762", "1810.04805", "2005.14165", "1512.03385", "1409.0473", "2010.11929", "1406.2661", "1312.6114",
    "1502.03167", "1412.6980", "1409.1556", "1704.04861", "1608.06993", "1611.05431", "1505.04597", "2103.00020",
    "2302.13971", "2307.09288", "1801.04381", "1703.06870", "1506.01497", "1409.3215", "1907.11692", "1910.10683",
    "2001.08361", "2203.02155", "1406.1078", "1311.2901", "1708.02002", "1807.03748",
]
MAX_CHARS = 20000


def fetch_html(arxiv_id):
    req = urllib.request.Request(fulltext.arxiv_html_url(arxiv_id), headers={"User-Agent": "exagium-experiment"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def run():
    lengths = []
    for aid in IDS:
        try:
            html = fetch_html(aid)
        except Exception:
            continue
        lengths.append(len(fulltext.results_text(html, MAX_CHARS)))
    return {"fetched": len(lengths), "with_results": sum(1 for n in lengths if n > 0),
            "results_chars": lengths, "median_chars": statistics.median(lengths) if lengths else 0}


def rule(result):
    try:
        fetched = int(result["fetched"])
        lengths = list(result["results_chars"])
    except (KeyError, TypeError, ValueError):
        return "invalid"
    if fetched < 20 or len(lengths) != fetched:
        return "invalid"
    long = sum(1 for x in lengths if x >= 500)
    return "holds" if long * 5 >= fetched * 3 else "fails"
