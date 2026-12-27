"""Field health rules; stale or missing sensor readings cannot rate current health."""
import math
from dataclasses import dataclass

from backend.config import get_settings
from backend.schemas import SensorSnapshot
from backend.services.farm_context import FarmContext
from backend.telemetry_time import is_fresh


@dataclass(frozen=True)
class HealthScore:
    score: int
    status: str
    reasons: list[str]


def _status(score: int) -> str:
    return "Healthy" if score >= 80 else "Watch" if score >= 60 else "Critical"


def _valid(value: float | None, minimum: float, maximum: float) -> float | None:
    return value if value is not None and math.isfinite(value) and minimum <= value <= maximum else None


def sensor_snapshot(ctx: FarmContext) -> SensorSnapshot:
    """Use raw sensor capture time, never a photo's or replay's arrival time."""
    fresh_seconds = get_settings().sensor_fresh_seconds
    empty = dict(temperature=None, humidity=None, soil_moisture=None)
    reading = ctx.latest_reading
    if reading is not None:
        source, captured_at, quality = reading, reading.timestamp, reading.timestamp_quality
    else:
        source = ctx.latest  # old imports may lack a raw sensor row
        captured_at = (source.sensor_timestamp or source.timestamp) if source else None
        quality = source.sensor_timestamp_quality if source else None
    if source is None or quality == "unknown" or captured_at is None:
        return SensorSnapshot(**empty, fresh_seconds=fresh_seconds)
    soil = _valid(source.soil_moisture, 0, 100)
    # Old firmware could not distinguish a disconnected probe from a 0% reading.
    if soil == 0 and quality != "device":
        soil = None
    values = dict(temperature=_valid(source.temperature, -40, 80),
                  humidity=_valid(source.humidity, 0, 100), soil_moisture=soil)
    metadata = dict(timestamp=captured_at, timestamp_quality=quality,
                    node_id=source.node_id, fresh_seconds=fresh_seconds)
    present = sum(value is not None for value in values.values())
    if not present:
        return SensorSnapshot(**values, **metadata, status="unavailable")
    if not is_fresh(captured_at, fresh_seconds):
        # Historical values are still available in the capture timeline and raw log.
        return SensorSnapshot(**empty, **metadata, status="stale")
    return SensorSnapshot(**values, **metadata, status="fresh" if present == 3 else "partial")


def compute(ctx: FarmContext, snapshot: SensorSnapshot | None = None) -> HealthScore:
    s, score, reasons = get_settings(), 100, []
    obs = snapshot or sensor_snapshot(ctx)
    if obs.status != "fresh":
        reason = {
            "stale": "No recent sensor reading; current field conditions are unknown.",
            "partial": "Some sensor channels are unavailable; field health cannot be rated.",
            "unavailable": "No valid sensor data recorded; field health is unknown.",
        }[obs.status]
        return HealthScore(0, "Unknown", [reason])
    if obs.soil_moisture < s.soil_moisture_min:
        score -= 20
        reasons.append(f"Low soil moisture ({obs.soil_moisture:.0f}%).")
    if obs.soil_moisture > s.soil_moisture_max:
        score -= 20
        reasons.append(f"High soil moisture ({obs.soil_moisture:.0f}%).")
    if obs.humidity > s.humidity_max:
        score -= 15
        reasons.append(f"High humidity ({obs.humidity:.0f}%).")
    if obs.temperature > s.temperature_max:
        score -= 15
        reasons.append(f"High temperature ({obs.temperature:.0f}C).")
    if ctx.active_alerts:
        score -= min(len(ctx.active_alerts) * 5, 25)
        reasons.append(f"{len(ctx.active_alerts)} active alert(s).")
    score = max(0, min(100, score))
    return HealthScore(score, _status(score), reasons or ["All monitored indicators within normal range."])
