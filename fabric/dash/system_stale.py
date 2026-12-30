"""Fallback for dash-snapshot.yml when system_view.py cannot run at all (an import broke, say): keep the last good
system.json but mark it "last good, not current", or remove the file if there is no good view, so the dashboard
never shows a stale view as current. Standard library only, no repo imports, so it runs when system_view.py cannot.

  python3 -I fabric/dash/system_stale.py OUT_JSON "why"
"""
import datetime as dt
import json
import sys
from pathlib import Path


def mark_stale(out, why):
    """Mark a good view not current, or remove a file that holds no view; return what was done."""
    out = Path(out)
    try:
        data = json.loads(out.read_text())
        if not isinstance(data, dict) or not isinstance(data.get("source"), dict) or "nodes" not in data:
            raise ValueError("no previous view")
    except (OSError, ValueError):
        out.unlink(missing_ok=True)
        return "system view did not run; no good view to keep"
    if data["source"].get("status") != "last good, not current":   # a view with no status reads as current: mark it too
        data["source"].update(status="last good, not current", error=why[:300],
                              failed_at=dt.datetime.now(dt.timezone.utc).isoformat())
        out.write_text(json.dumps(data, separators=(",", ":")))
    return "system view did not run; kept the last good view, marked not current"


if __name__ == "__main__":
    print(mark_stale(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "system view did not run"))
