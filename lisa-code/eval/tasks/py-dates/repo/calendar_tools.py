from datetime import date, timedelta


def days_between(start, end):
    """Dates from start to end, both included. Empty when end is before start."""
    out = []
    d = start
    while d < end:
        out.append(d)
        d += timedelta(days=1)
    return out


def month_ranges(start, end):
    """Split [start, end] (both included) into (first, last) pairs, one per calendar month."""
    out = []
    d = start
    while d <= end:
        nxt = date(d.year, d.month + 1, 1)
        last = min(nxt - timedelta(days=1), end)
        out.append((d, last))
        d = nxt
    return out


def weekdays(start, end):
    """Monday-to-Friday dates from start to end, both included."""
    return [d for d in days_between(start, end) if d.weekday() < 5]
