"""Stuck-sensor rule: a channel whose value has not changed for longer than its window.

Separate from FlyBrain on purpose. FlyBrain and every other method in the Part 5
comparison score one reading at a time, and a stuck value usually looks like a
normal reading (stuck AUROC 0.488-0.560 everywhere, docs/FLYBRAIN_RESULTS.md). A
stuck sensor is only visible in the sequence, so this is a plain rule on each
node's latest readings, not a model. Status only: it never raises an alert.

A run is a stretch of exactly equal values with no reporting gap over
MAX_GAP_MINUTES; a missing value or a longer gap starts a new run (a node that was
offline did not report the same value meanwhile). A channel is flagged when its
current run has lasted at least its window (STUCK_HOURS).

Windows were measured, not guessed (scripts/flybrain/part9_stuck_durations.py,
test_runs/flybrain/part9_stuck_durations.json): on normal readings from the radish
ESP32 + DHT22 + capacitive node and Gage's own node, they are the shortest of a
fixed list of windows that flag under 2 % of readings. Flag rates: temperature
0.398 % radish / 0 % node, humidity 0 % / 0 %, soil moisture 0 % / 0 %. The earlier
fixed rule (12 readings in a row) flagged 51-66 % of soil readings: soil moisture
legitimately holds the same whole-percent value for hours.
"""
from datetime import timedelta

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from backend.models import SensorReading

STUCK_HOURS = {"temperature": 1.0, "humidity": 0.5, "soil_moisture": 12.0}
MAX_GAP_MINUTES = 60
CHANNELS = ("temperature", "humidity", "soil_moisture")
LABELS = {"temperature": "Temperature", "humidity": "Humidity", "soil_moisture": "Soil moisture"}
UNITS = {"temperature": "°C", "humidity": "%", "soil_moisture": "%"}


def trailing_run(values: list) -> tuple[object, int]:
    """(value, length) of the run of identical values at the end of `values`."""
    if not values or values[-1] is None:
        return None, 0
    last, n = values[-1], 0
    for v in reversed(values):
        if v is None or v != last:
            break
        n += 1
    return last, n


def unchanged(readings: list, ch: str, max_gap_minutes: int = MAX_GAP_MINUTES) -> dict:
    """The current run of one channel in `readings` (oldest first): its value, number of
    readings, first reading's time and duration in hours. A missing value, a change or a
    reporting gap longer than max_gap_minutes ends a run."""
    if not readings or getattr(readings[-1], ch) is None:
        return {"value": None, "readings": 0, "since": None, "hours": 0.0}
    last = getattr(readings[-1], ch)
    gap = timedelta(minutes=max_gap_minutes)
    start = len(readings) - 1
    while start > 0:
        prev = readings[start - 1]
        if getattr(prev, ch) != last or readings[start].timestamp - prev.timestamp > gap:
            break
        start -= 1
    since = readings[start].timestamp
    return {"value": last, "readings": len(readings) - start, "since": since,
            "hours": (readings[-1].timestamp - since).total_seconds() / 3600}


def check(readings: list, hours: dict | None = None) -> list[dict]:
    """One node's readings, oldest first -> one entry per channel."""
    hours = hours or STUCK_HOURS
    out = []
    for ch in CHANNELS:
        u = unchanged(readings, ch)
        out.append({
            "channel": ch, "label": LABELS[ch], "unit": UNITS[ch], "window_hours": hours[ch],
            "stuck": u["readings"] > 1 and u["hours"] >= hours[ch], "value": u["value"],
            "run": u["readings"], "unchanged_hours": round(u["hours"], 2), "since": u["since"],
            "last_at": readings[-1].timestamp if readings else None,
        })
    return out


def status(db: Session, farm_id: int) -> dict:
    """API view: per node and channel, whether the latest readings are stuck."""
    known_time = or_(SensorReading.timestamp_quality.is_(None), SensorReading.timestamp_quality != "unknown")
    node_ids = list(db.execute(
        select(SensorReading.node_id).where(SensorReading.farm_id == farm_id, known_time).distinct()
    ).scalars())
    lookback = timedelta(hours=max(STUCK_HOURS.values()) + 1)
    nodes, stuck = [], []
    for node_id in sorted(node_ids):
        latest_at = db.execute(
            select(SensorReading.timestamp).where(SensorReading.farm_id == farm_id,
                                                  SensorReading.node_id == node_id, known_time)
            .order_by(SensorReading.timestamp.desc()).limit(1)
        ).scalar_one()
        recent = list(db.execute(
            select(SensorReading).where(SensorReading.farm_id == farm_id, SensorReading.node_id == node_id,
                                        SensorReading.timestamp >= latest_at - lookback, known_time)
            .order_by(SensorReading.timestamp, SensorReading.id)
        ).scalars())
        channels = check(recent)
        nodes.append({"node_id": node_id, "readings_checked": len(recent), "channels": channels})
        stuck += [{"node_id": node_id, **c} for c in channels if c["stuck"]]
    windows = ", ".join(f"{LABELS[c].lower()} {_fmt_hours(STUCK_HOURS[c])}" for c in CHANNELS)
    return {
        "rule": f"A channel is flagged when its value has not changed for: {windows} "
                f"(a reporting gap over {MAX_GAP_MINUTES} minutes starts the count again).",
        "window_hours": STUCK_HOURS,
        "any_stuck": bool(stuck),
        "stuck": stuck,
        "nodes": nodes,
        "note": "A plain rule on the latest readings, separate from the FlyBrain score: no model in "
                "the FlyBrain comparison could tell a stuck reading from a normal one. Information "
                "only: it raises no alert.",
    }


def _fmt_hours(h: float) -> str:
    return f"{int(h * 60)} minutes" if h < 1 else (f"{h:g} hour" if h == 1 else f"{h:g} hours")
