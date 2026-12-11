"""P42 step 2a: script check that research-card quotes appear verbatim in their source."""
import re


def _norm(s):
    return " ".join(s.split())


def _quotes(text):
    return re.findall(r'"([^"]+)"', text or "")


def check_quotes(card, source_text):
    """Quoted strings from card's (a)/(c) fields that are not in source_text verbatim (whitespace-normalised)."""
    src = _norm(source_text)
    out = []
    for field in ("a", "c"):
        for q in _quotes(card.get(field, "")):
            if _norm(q) not in src:
                out.append(q)
    return out
