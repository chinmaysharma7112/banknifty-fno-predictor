"""NSE session timing helpers (local IST clock)."""

from __future__ import annotations

from datetime import datetime, time, timedelta

from config import MARKET_CLOSE, MARKET_OPEN, REGIME


def _parse_hm(value: str) -> time:
    hour, minute = value.split(":")
    return time(int(hour), int(minute))


def _minutes_since_midnight(dt: datetime) -> int:
    return dt.hour * 60 + dt.minute


def market_open_time() -> time:
    return _parse_hm(MARKET_OPEN)


def market_close_time() -> time:
    return _parse_hm(MARKET_CLOSE)


def tradable_start_time() -> time:
    open_min = _minutes_since_midnight(datetime.combine(datetime.today(), market_open_time()))
    start = open_min + REGIME["exclude_open_minutes"]
    return time(start // 60, start % 60)


def tradable_end_time() -> time:
    close_min = _minutes_since_midnight(datetime.combine(datetime.today(), market_close_time()))
    end = close_min - REGIME["exclude_close_minutes"]
    return time(end // 60, end % 60)


def is_weekday(dt: datetime | None = None) -> bool:
    dt = dt or datetime.now()
    return dt.weekday() < 5


def is_market_session(dt: datetime | None = None) -> bool:
    """True between 09:15 and 15:30 on weekdays."""
    dt = dt or datetime.now()
    if not is_weekday(dt):
        return False
    t = dt.time()
    return market_open_time() <= t <= market_close_time()


def is_tradable_window(dt: datetime | None = None) -> bool:
    """True in 80% mode window: 09:30–15:15 on weekdays."""
    dt = dt or datetime.now()
    if not is_weekday(dt):
        return False
    t = dt.time()
    return tradable_start_time() <= t <= tradable_end_time()


def seconds_until_market_close(dt: datetime | None = None) -> int:
    dt = dt or datetime.now()
    close = datetime.combine(dt.date(), market_close_time())
    return max(0, int((close - dt).total_seconds()))


def seconds_until_next_minute(dt: datetime | None = None) -> int:
    dt = dt or datetime.now()
    nxt = (dt + timedelta(minutes=1)).replace(second=0, microsecond=0)
    return max(1, int((nxt - dt).total_seconds()) + 5)


def session_status(dt: datetime | None = None) -> str:
    dt = dt or datetime.now()
    if not is_weekday(dt):
        return "weekend — market closed"
    if dt.time() < market_open_time():
        return f"pre-market — opens at {MARKET_OPEN}"
    if dt.time() > market_close_time():
        return "market closed for today"
    if not is_tradable_window(dt):
        if dt.time() < tradable_start_time():
            return f"open — tradable window starts {tradable_start_time().strftime('%H:%M')}"
        return f"near close — tradable window ended {tradable_end_time().strftime('%H:%M')}"
    left = seconds_until_market_close(dt)
    return f"live session — {left // 60}m {left % 60}s until {MARKET_CLOSE}"
