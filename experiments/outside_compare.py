"""K559: agreement between one run's own telemetry and the outside measurement of the same run."""
PLAN = ("Per run: the self-report's run()-only CPU (self_cpu_user_s + self_cpu_system_s, plus waited_children where "
        "readable) must be <= outside tree user_s + sys_s plus a calibrated overhead, and its wall_s <= outside "
        "wall_s; null with a reason where either side is unreadable.")

OVERHEAD_S = 0.05


def _num(rec, key):
    v = rec.get(key) if isinstance(rec, dict) else None
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _out(rec, key):
    v = _num(rec, key)
    return v if v is not None else f"outside {key} unreadable: {rec.get('reasons', {}).get(key, 'no reading')}"


def agree(self_rec, outside_rec, overhead_s):
    """Pure: (True|False, reason), or (None, reason) where a needed reading is missing. None is never 0."""
    if not isinstance(self_rec, dict) or not isinstance(outside_rec, dict):
        return None, "missing record"
    vals = []
    for key in ("user_s", "sys_s"):
        v = _num(outside_rec, key)
        if v is None:
            return None, _out(outside_rec, key)
        vals.append(v)
    outside_cpu = vals[0] + vals[1]
    self_cpu = 0.0
    for who in ("self_cpu_user_s", "self_cpu_system_s"):
        v = _num(self_rec, who)
        if v is None:
            return None, f"self {who} unreadable: {self_rec.get('unavailable', {}).get(who, 'no reading')}"
        self_cpu += v
    for who in ("waited_children_cpu_user_s", "waited_children_cpu_system_s"):
        v = _num(self_rec, who)
        if v is not None:
            self_cpu += v   # children may be legitimately missing; the self reading alone still decides
    wall = _num(self_rec, "wall_s")
    if wall is None:
        return None, f"self wall_s unreadable: {self_rec.get('unavailable', {}).get('wall_s', 'no reading')}"
    outside_wall = _num(outside_rec, "wall_s")
    if outside_wall is None:
        return None, _out(outside_rec, "wall_s")
    ok = self_cpu <= outside_cpu + overhead_s and wall <= outside_wall
    return ok, (f"self CPU {self_cpu}s vs outside {outside_cpu}s + {overhead_s}s overhead; "
                f"wall {wall}s vs outside {outside_wall}s")


def run():
    return {}


def rule(r):
    return {"verdict": "invalid", "why": "not yet measured"}
