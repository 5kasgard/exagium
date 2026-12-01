"""Parse a 429 reply into a pool reset time."""
import re
from email.utils import parsedate_to_datetime


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def reset_time(status, headers, now):
    """Return None unless status is 429; otherwise now + retry-after seconds, defaulting to 60.
    If Retry-After is an HTTP-date, return that timestamp directly.
    """
    if status != 429:
        return None
    value = (headers or {}).get("retry-after")
    if value is None:
        return now + 60
    # Try parsing as seconds (integer or float)
    match = _NUM.fullmatch(str(value).strip())
    if match:
        try:
            seconds = float(match.group())
        except ValueError:
            return now + 60
        if seconds < 0:
            return now + 60
        return now + seconds
    # Try parsing as HTTP-date
    try:
        dt = parsedate_to_datetime(value)
        return dt.timestamp()
    except (ValueError, TypeError):
        return now + 60
