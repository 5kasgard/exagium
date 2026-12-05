"""Per-source-domain survival ledger.

Keys counts by the source domain of a URL (lowercased host, leading 'www.' stripped).
Provides a score with a fixed prior so an unseen domain scores neutral.
"""
import urllib.parse


def _domain(url):
    """Extract domain from URL: lowercased host with leading 'www.' stripped."""
    try:
        host = urllib.parse.urlparse(url).netloc.lower()
    except Exception:
        host = ""
    if host.startswith("www."):
        host = host[4:]
    return host


def record(ledger, url, kept, offered):
    """Record kept/offered counts for a URL's domain in the ledger (mutates ledger)."""
    domain = _domain(url)
    if not domain:
        return
    entry = ledger.get(domain)
    if entry is None:
        entry = {"kept": 0, "offered": 0}
        ledger[domain] = entry
    entry["kept"] += int(kept)
    entry["offered"] += int(offered)


def score(ledger, domain, prior_kept=1, prior_offered=2):
    """Return (kept + prior_kept) / (offered + prior_offered) for a domain: an unseen domain scores the neutral prior
    (0.5 by default). A ratio, so callers can rank domains (K167 compares it by AUC)."""
    domain = domain.lower()
    if domain.startswith("www."):
        domain = domain[4:]
    entry = ledger.get(domain)
    entry = entry or {"kept": 0, "offered": 0}
    return (entry["kept"] + prior_kept) / (entry["offered"] + prior_offered)
