"""Pure due-time generator for a daily or hourly slot spec (K222)."""
import datetime as dt

UTC = dt.timezone.utc


def adoption_verdict(object_met, github_late, n):
    """
    Pure adoption-rule verdict from two shares.
    Returns 'adopt' when n > 0 and object_met >= 0.95 and github_late >= 0.20.
    Returns 'null' when n > 0 and either threshold is not met.
    Returns 'invalid' when n == 0 or either share is None.
    """
    if n == 0 or object_met is None or github_late is None:
        return 'invalid'
    if object_met >= 0.95 and github_late >= 0.20:
        return 'adopt'
    return 'null'


def _utc(t):
    """An aware UTC datetime; a naive time is read as UTC (as backlog.ts does)."""
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC)


def slots_to_record(due_list, recorded, now):
    """Sorted due datetimes d in due_list with d <= now (both aware via _utc) and d not in recorded."""
    now = _utc(now)
    recorded_aware = {_utc(d) for d in recorded}
    out = [d for d in due_list if _utc(d) <= now and _utc(d) not in recorded_aware]
    out.sort()
    return out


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


def lateness_min(due, started):
    """Signed whole-minute difference started minus due (float), or None if the run never started."""
    if started is None:
        return None
    return (_utc(started) - _utc(due)).total_seconds() / 60.0


def late_slots(due_list, starts, threshold_min=10):
    """Count slots whose start is missing (None) or more than threshold_min late."""
    n = 0
    for due in due_list:
        late = lateness_min(due, starts.get(due))
        if late is None or late > threshold_min:
            n += 1
    return n


def met_share(due_list, starts, tol_min):
    """Fraction of slots whose start is not None and within tol_min of due, or None if due_list is empty."""
    if not due_list:
        return None
    met = 0
    for due in due_list:
        late = lateness_min(due, starts.get(due))
        if late is not None and abs(late) <= tol_min:
            met += 1
    return met / len(due_list)


def watchdog_stale(last_tick, now, max_gap_min=2):
    """Return True if last_tick is None or the whole-minute gap now - last_tick exceeds max_gap_min."""
    if last_tick is None:
        return True
    last_tick = _utc(last_tick)
    now = _utc(now)
    gap_min = int((now - last_tick).total_seconds() // 60)
    return gap_min > max_gap_min
