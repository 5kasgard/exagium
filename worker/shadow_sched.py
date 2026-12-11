"""Pure due-time and lateness core for the shadow scheduler."""
import datetime as dt

def _field(s, lo, hi, sun=False):
    out = set()
    for p in s.split(','):
        p = p.strip()
        vals = range(lo, hi + 1) if p == '*' else range(lo, hi + 1, int(p[2:])) if p.startswith('*/') else [int(p)]
        for v in vals:
            v = 0 if sun and v == 7 else v
            if not lo <= v <= hi:
                raise ValueError(s)
            out.add(v)
    return out

def due_times(cron, since, until):
    f = cron.split()
    if len(f) != 5:
        raise ValueError(cron)
    mi, ho, dom, mo, dow = (_field(f[0], 0, 59), _field(f[1], 0, 23), _field(f[2], 1, 31),
                            _field(f[3], 1, 12), _field(f[4], 0, 7, True))
    dw, ww = f[2].strip() == '*', f[4].strip() == '*'
    t = since.replace(second=0, microsecond=0)
    if t < since:
        t += dt.timedelta(minutes=1)
    out = []
    while t < until:
        d, w = t.day in dom, ((t.weekday() + 1) % 7) in dow
        ok_day = (d and w) if (dw or ww) else (d or w)
        if t.minute in mi and t.hour in ho and t.month in mo and ok_day:
            out.append(t)
        t += dt.timedelta(minutes=1)
    return out

def reconcile(due, started, now, late_min=10, ok_min=2):
    starts = list(started)
    grace, late, ok = (dt.timedelta(minutes=1), dt.timedelta(minutes=late_min),
                       dt.timedelta(minutes=ok_min))
    out = []
    due = sorted(due)
    for n, T in enumerate(due):
        # a start belongs to one slot only: the window ends where the next slot's window begins, so a skipped
        # slot is 'missed', not 'late' by the next slot's start (review 2026-12-11)
        end = due[n + 1] - grace if n + 1 < len(due) else None
        cand = [s for s in starts if s >= T - grace and (end is None or s < end)]
        s = min(cand) if cand else None
        if s is None:
            status = 'missed' if now > T + late else 'pending'
        elif abs(s - T) <= ok:
            status = 'met'
        elif s - T > late:
            status = 'late'
        else:
            status = 'pending'
        out.append({'due': T, 'started': s, 'status': status})
    return out
