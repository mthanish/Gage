"""UTC and capture-time helpers; existing database timestamps are naive UTC."""
from datetime import datetime, timezone

MAX_CLOCK_SKEW_SECONDS = 30


def utc_naive(value: datetime) -> datetime:
    return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def capture_age_seconds(value: datetime, now: datetime | None = None) -> float:
    return (utc_naive(now or utc_now()) - utc_naive(value)).total_seconds()


def valid_capture_time(value: datetime) -> datetime:
    value = utc_naive(value)
    if capture_age_seconds(value) < -MAX_CLOCK_SKEW_SECONDS:
        raise ValueError("capture timestamp is too far in the future")
    return value


def is_fresh(value: datetime, max_age_seconds: int, now: datetime | None = None) -> bool:
    return -MAX_CLOCK_SKEW_SECONDS <= capture_age_seconds(value, now) <= max_age_seconds
