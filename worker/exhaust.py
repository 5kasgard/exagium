"""Parse a 429 reply into a pool reset time."""
import re
from email.utils import parsedate_to_datetime

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def reset_time(status, headers, now):
    """Return None unless status is 429; otherwise now + retry-after seconds, defaulting to 60."""
    if status != 429:
        return None
    value = (headers or {}).get("retry-after")
    if value is None:
        return now + 60
    # First try parsing as seconds (integer or float)
    match = _NUM.fullmatch(str(value).strip())
    if match:
        try:
            seconds = float(match.group())
        except ValueError:
            return now + 60
        if seconds < 0:
            return now + 60
        return now + seconds
    # Then try parsing as HTTP-date
    try:
        retry_date = parsedate_to_datetime(str(value))
        if retry_date.tzinfo is None:
            retry_date = retry_date.replace(tzinfo=__import__('datetime').timezone.utc)
        seconds = retry_date.timestamp() - now
        if seconds < 0:
            return now + 60
        return now + seconds
    except (ValueError, TypeError, OverflowError):
        return now + 60
