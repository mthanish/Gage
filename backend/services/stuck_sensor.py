"""Stuck-sensor rule: a channel that reports the exact same value 12 readings in a row.

Separate from FlyBrain on purpose. FlyBrain and every other method in the Part 5
comparison score one reading at a time, and a stuck value usually looks like a
normal reading (stuck AUROC 0.49-0.56 everywhere, docs/FLYBRAIN_RESULTS.md). A
stuck sensor is only visible in the sequence, so this is a plain rule on each
node's latest readings, not a model.

A missing value (None) breaks a run: a reading that didn't report a channel did
not repeat it. Equality is exact; the ESP32 sends rounded values, so two genuine
readings can be equal, which is why a single repeat is never enough.

Measured (test_runs/flybrain/part8_stuck_rule.json, part8_stuck_run_lengths.json):
12 in a row is right for humidity, but on this hardware normal readings repeat far
more often for slow channels. Soil moisture (whole percent) is flagged at 51 % of
Gage's own node readings and 66 % of the radish ESP32 data; temperature at 18 % and
12 %. Choosing a per-channel run length is an open item (docs/OPEN_ITEMS.md); until
then the dashboard words a flag as "same value N readings in a row", not "broken".
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import SensorReading

STUCK_RUN = 12            # identical readings in a row before a channel is flagged
LOOKBACK = 500            # readings per node to look at; runs longer than this say "at least"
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


def check(readings: list, run_len: int = STUCK_RUN) -> list[dict]:
    """One node's readings, oldest first -> one entry per channel."""
    out = []
    for ch in CHANNELS:
        values = [getattr(r, ch) for r in readings]
        value, n = trailing_run(values)
        since = readings[len(readings) - n].timestamp if n else None
        out.append({
            "channel": ch, "label": LABELS[ch], "unit": UNITS[ch],
            "stuck": n >= run_len, "value": value, "run": n,
            "run_is_at_least": n == len(readings) == LOOKBACK,
            "since": since, "last_at": readings[-1].timestamp if readings else None,
        })
    return out


def status(db: Session, farm_id: int) -> dict:
    """API view: per node and channel, whether the latest readings are stuck."""
    node_ids = list(db.execute(
        select(SensorReading.node_id).where(SensorReading.farm_id == farm_id).distinct()
    ).scalars())
    nodes, stuck = [], []
    for node_id in sorted(node_ids):
        latest = list(db.execute(
            select(SensorReading).where(SensorReading.farm_id == farm_id, SensorReading.node_id == node_id)
            .order_by(SensorReading.timestamp.desc(), SensorReading.id.desc()).limit(LOOKBACK)
        ).scalars())[::-1]
        channels = check(latest)
        nodes.append({"node_id": node_id, "readings_checked": len(latest), "channels": channels})
        stuck += [{"node_id": node_id, **c} for c in channels if c["stuck"]]
    return {
        "rule": f"A channel is flagged when it reports the exact same value {STUCK_RUN} readings in a row.",
        "run_length": STUCK_RUN,
        "any_stuck": bool(stuck),
        "stuck": stuck,
        "nodes": nodes,
        "note": "A plain rule on the latest readings, separate from the FlyBrain score: no model in "
                "the FlyBrain comparison could tell a stuck reading from a normal one.",
    }
