"""Citation following: pick the cited works of one OpenAlex record for the research pool. Pure: no network calls."""


def follow_ids(work, limit, pool=()):
    """Up to `limit` OpenAlex work IDs from the record's referenced_works, in record order, skipping IDs in `pool`,
    non-string entries and repeats. [] for an empty or malformed record."""
    refs = work.get("referenced_works") if isinstance(work, dict) else None
    if not isinstance(refs, list) or not isinstance(limit, int) or limit <= 0:
        return []
    seen = set(pool)
    out = []
    for r in refs:
        if isinstance(r, str) and r and r not in seen:
            seen.add(r)
            out.append(r)
            if len(out) == limit:
                break
    return out
