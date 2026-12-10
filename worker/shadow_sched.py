import datetime as dt
from typing import List, Dict, Any


def _parse_field(field: str, min_val: int, max_val: int) -> set[int]:
    if field == '*':
        return set(range(min_val, max_val + 1))
    if field.startswith('*/'):
        return set(range(min_val, max_val + 1, int(field[2:])))
    values = set()
    for part in field.split(','):
        if '-' in part:
            a, b = map(int, part.split('-'))
            values.update(range(a, b + 1))
        else:
            values.add(int(part))
    return values


def due_times(cron: str, since: dt.datetime, until: dt.datetime) -> List[dt.datetime]:
    parts = cron.strip().split()
    if len(parts) != 5:
        raise ValueError("cron must have 5 fields")
    m, h, dom, mon, dow = [_parse_field(p, *r) for p, r in zip(parts, [(0,59),(0,23),(1,31),(1,12),(0,6)])]
    since = since if since.tzinfo else since.replace(tzinfo=dt.timezone.utc)
    until = until if until.tzinfo else until.replace(tzinfo=dt.timezone.utc)
    res, cur = [], since.replace(second=0, microsecond=0)
    if cur < since:
        cur += dt.timedelta(minutes=1)
    while cur < until:
        if cur.minute in m and cur.hour in h and cur.day in dom and cur.month in mon and cur.weekday() in dow:
            res.append(cur)
        cur += dt.timedelta(minutes=1)
    return res


def reconcile(due: List[dt.datetime], started: List[dt.datetime], now: dt.datetime,
              late_min: int = 10, ok_min: int = 2) -> List[Dict[str, Any]]:
    now = now if now.tzinfo else now.replace(tzinfo=dt.timezone.utc)
    started = sorted(s if s.tzinfo else s.replace(tzinfo=dt.timezone.utc) for s in started)
    res = []
    for d in due:
        d = d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)
        ws = d - dt.timedelta(minutes=1)
        ms = next((s for s in started if s >= ws), None)
        if ms:
            diff = (ms - d).total_seconds() / 60
            status = 'met' if diff <= ok_min else 'late' if diff > late_min else 'pending'
        else:
            status = 'missed' if now > d + dt.timedelta(minutes=late_min) else 'pending'
        res.append({'due': d, 'started': ms, 'status': status})
    return res
