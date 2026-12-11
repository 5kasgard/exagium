"""Pure due-time generator for a daily or hourly slot spec (K222)."""
import datetime as dt

UTC = dt.timezone.utc


def _utc(t):
    """An aware UTC datetime; a naive time is read as UTC (as backlog.ts does)."""
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC)


def due_times(spec, start, end):
    """Sorted aware UTC slot datetimes in [start, end) for ('hourly', minute) or ('daily', hour, minute)."""
    start, end = _utc(start), _utc(end)
    if start >= end:
        return []
    if spec[0] == "hourly" and len(spec) == 2:
        minute = int(spec[1])
        step = dt.timedelta(hours=1)
        slot = start.replace(minute=minute, second=0, microsecond=0)
        if slot < start:
            slot += step
    elif spec[0] == "daily" and len(spec) == 3:
        hour, minute = int(spec[1]), int(spec[2])
        step = dt.timedelta(days=1)
        slot = start.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if slot < start:
            slot += step
    else:
        raise ValueError("spec must be ('hourly', minute) or ('daily', hour, minute)")
    out = []
    while slot < end:
        out.append(slot)
        slot += step
    return out
