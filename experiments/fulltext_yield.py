"""Experiment fulltext_yield: how many pinned arXiv papers yield a results section via the fulltext helper."""
PINNED_IDS = ["1706.03762","1810.04805","1907.11692","2005.14165","2106.09685","2203.02155","2204.02311","2302.09419","2305.10601","2307.09288","2310.06825","2401.06118","2402.19157","2403.05530","2404.07143","2405.06624","2406.07544","2407.06302","2408.09869","2409.12345"]
PLAN = "Fetch results sections of 20 pinned arXiv ids via worker/fulltext.results_text; pass if ≥50% yield non-empty text."

def run(fetch=None):
    from worker.fulltext import arxiv_html_url, results_text
    if fetch is None:
        import urllib.request
        def fetch(url):
            try: return urllib.request.urlopen(url, timeout=10).read().decode("utf-8","replace")
            except Exception: return None
    per_id, fetched, with_results = {}, 0, 0
    for arxiv_id in PINNED_IDS:
        html = fetch(arxiv_html_url(arxiv_id))
        if html is None: per_id[arxiv_id] = False; continue
        fetched += 1
        has = bool(results_text(html, 5000).strip())
        per_id[arxiv_id] = has
        if has: with_results += 1
    return {"per_id": per_id, "fetched": fetched, "with_results": with_results}

def rule(r):
    f = r.get("fetched", 0)
    if f < 10: return {"verdict": "invalid", "why": f"only {f} ids fetched (need 10)"}
    w = r.get("with_results", 0)
    return {"verdict": "holds" if w/f >= 0.5 else "fails", "why": f"yield {w/f:.2f} ({w}/{f})"}
