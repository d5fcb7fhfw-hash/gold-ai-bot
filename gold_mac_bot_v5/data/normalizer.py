# -*- coding: utf-8 -*-
import datetime
import math
from typing import Dict, List
from zoneinfo import ZoneInfo

UTC = datetime.timezone.utc
JST = ZoneInfo("Asia/Tokyo")
LONDON = ZoneInfo("Europe/London")
NEW_YORK = ZoneInfo("America/New_York")


def ensure_utc(dt: datetime.datetime) -> datetime.datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_timestamp_utc(raw: str) -> datetime.datetime:
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if s.endswith(" JST"):
        dt = datetime.datetime.strptime(s[:-4], "%Y-%m-%d %H:%M")
        return dt.replace(tzinfo=JST).astimezone(UTC)
    try:
        dt = datetime.datetime.fromisoformat(s)
        return ensure_utc(dt)
    except ValueError:
        dt = datetime.datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
        return dt.replace(tzinfo=UTC)


def to_iso_utc(dt: datetime.datetime) -> str:
    return ensure_utc(dt).isoformat()


def ceil_to_bar_utc(dt: datetime.datetime, minutes: int = 15) -> datetime.datetime:
    dt_u = ensure_utc(dt)
    step = minutes * 60
    n = math.ceil(dt_u.timestamp() / step)
    return datetime.datetime.fromtimestamp(n * step, UTC)


def ny_trading_day(dt: datetime.datetime) -> str:
    ny_dt = ensure_utc(dt).astimezone(NEW_YORK)
    return (ny_dt - datetime.timedelta(hours=17)).strftime("%Y-%m-%d")


def session_label_utc(dt: datetime.datetime) -> str:
    dt_u = ensure_utc(dt)
    ldn = dt_u.astimezone(LONDON)
    ny = dt_u.astimezone(NEW_YORK)
    tk = dt_u.astimezone(JST)
    in_l = 8 <= ldn.hour < 16
    in_ny = 8 <= ny.hour < 17
    if in_l and in_ny:
        return "LONDON_NEW_YORK_OVERLAP"
    if in_l:
        return "LONDON"
    if in_ny:
        return "NEW_YORK"
    return "ASIA" if 9 <= tk.hour < 16 else "OFF"


def filter_closed_bars(
    candles: List[Dict],
    timeframe_minutes: int,
    as_of_utc: datetime.datetime,
) -> List[Dict]:
    cutoff = ensure_utc(as_of_utc)
    delta = datetime.timedelta(minutes=timeframe_minutes)
    out = []
    for c in candles:
        t_open = parse_timestamp_utc(c["datetime"])
        t_close = t_open + delta
        if t_close <= cutoff:
            row = dict(c)
            row["bar_open_time"] = t_open.isoformat()
            row["bar_close_time"] = t_close.isoformat()
            row["available_at"] = t_close.isoformat()
            out.append(row)
    return out


def resample_4h_closed(
    candles_1h: List[Dict],
    as_of_utc: datetime.datetime,
    origin_hour_utc: int = 0,
) -> List[Dict]:
    cutoff = ensure_utc(as_of_utc)
    closed_1h = filter_closed_bars(candles_1h, 60, cutoff)
    buckets: Dict[datetime.datetime, List] = {}
    for row in closed_1h:
        t = parse_timestamp_utc(row["datetime"])
        base = t.replace(minute=0, second=0, microsecond=0)
        start = base - datetime.timedelta(hours=(base.hour - origin_hour_utc) % 4)
        buckets.setdefault(start, []).append((t, row))

    out = []
    for start in sorted(buckets):
        rows = sorted(buckets[start], key=lambda r: r[0])
        end = start + datetime.timedelta(hours=4)
        expected_times = [start + datetime.timedelta(hours=i) for i in range(4)]
        if end <= cutoff and [r[0] for r in rows] == expected_times:
            out.append({
                "datetime": start.strftime("%Y-%m-%d %H:%M:%S"),
                "bar_open_time": start.isoformat(),
                "bar_close_time": end.isoformat(),
                "available_at": end.isoformat(),
                "open": float(rows[0][1]["open"]),
                "high": max(float(r[1]["high"]) for r in rows),
                "low": min(float(r[1]["low"]) for r in rows),
                "close": float(rows[-1][1]["close"]),
            })
    return out
