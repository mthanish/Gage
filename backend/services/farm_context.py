"""Farm Context Engine — the ONE place that assembles everything the AI needs
about a farm before any prompt is built. Nothing else in the backend should
gather AI context or read these tables for prompting purposes.

`build()` returns an immutable FarmContext snapshot: farmer, farm, crop, location,
latest + recent observations, latest sensor reading, active alerts, recent
conversation (memory), and computed sensor trends (latest vs previous observation).
"""
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, aliased

from backend.models import (
    Alert,
    AnomalyScore,
    Conversation,
    Farm,
    Farmer,
    Observation,
    SensorReading,
    NodeHealth,
)

RECENT_OBSERVATIONS = 10
RECENT_CONVERSATION = 5


@dataclass(frozen=True)
class Trend:
    metric: str            # soil_moisture | humidity | temperature
    current: float
    previous: float
    delta: float           # current - previous (rounded)
    direction: str         # up | down | flat
    days_ago: int          # age gap to the compared observation

    @property
    def unit(self) -> str:
        return "C" if self.metric == "temperature" else "%"

    @property
    def since(self) -> str:
        if self.days_ago <= 0:
            return "the previous observation"
        return f"{self.days_ago} day{'s' if self.days_ago != 1 else ''} ago"


@dataclass(frozen=True)
class FarmContext:
    farmer: Farmer
    farm: Farm
    latest: Observation | None
    recent: list[Observation]                 # newest first, up to RECENT_OBSERVATIONS
    latest_reading: SensorReading | None
    active_alerts: list[Alert]
    conversation: list[Conversation]          # oldest first (chat memory)
    trends: list[Trend] = field(default_factory=list)
    latest_anomaly: AnomalyScore | None = None   # FlyBrain score of a recent reading
    node_readings: list[SensorReading] = field(default_factory=list)
    node_health: dict[str, NodeHealth | None] = field(default_factory=dict)

    @property
    def crop_type(self) -> str:
        return self.farm.crop_type

    @property
    def location(self) -> str:
        parts = [p for p in (self.farm.village,) if p]
        return ", ".join(parts) if parts else "unknown"


def _gap_days(a: datetime, b: datetime) -> int:
    from datetime import timezone
    if a.tzinfo is not None:
        a = a.astimezone(timezone.utc).replace(tzinfo=None)
    if b.tzinfo is not None:
        b = b.astimezone(timezone.utc).replace(tzinfo=None)
    return max(0, (a - b).days)


def _trends(recent: list[Observation]) -> list[Trend]:
    """Compare the latest observation with the previous one, per sensor metric."""
    if len(recent) < 2:
        return []
    cur, prev = recent[0], recent[1]
    days_ago = _gap_days(cur.timestamp, prev.timestamp)
    out: list[Trend] = []
    for metric in ("soil_moisture", "humidity", "temperature"):
        c, p = getattr(cur, metric), getattr(prev, metric)
        if c is None or p is None:
            continue
        delta = round(c - p, 1)
        direction = "up" if delta > 0 else "down" if delta < 0 else "flat"
        out.append(Trend(metric, c, p, delta, direction, days_ago))
    return out


def _known_capture(model, column_name: str) -> tuple:
    """Legacy server-timed rows are usable; explicit unknown-clock are not."""
    quality = getattr(model, column_name, None)
    return () if quality is None else (or_(quality.is_(None), quality != "unknown"),)


def build(db: Session, farm: Farm) -> FarmContext:
    recent = list(db.execute(
        select(Observation)
        .where(Observation.farm_id == farm.id, *_known_capture(Observation, "sensor_timestamp_quality"))
        .order_by(Observation.timestamp.desc())
        .limit(RECENT_OBSERVATIONS)
    ).scalars())

    # Latest known-time capture per node; do not collapse separate plots or
    # mistake unknown-clock historical backlog for current evidence.
    other = aliased(SensorReading)
    newest_id = (select(other.id).where(
        other.farm_id == farm.id, other.node_id == SensorReading.node_id,
        *_known_capture(other, "timestamp_quality"),
    ).order_by(other.timestamp.desc(), other.id.desc()).limit(1).correlate(SensorReading).scalar_subquery())
    node_readings = list(db.execute(select(SensorReading).where(
        SensorReading.farm_id == farm.id, SensorReading.id == newest_id,
    ).order_by(SensorReading.timestamp.desc(), SensorReading.id.desc())).scalars())
    latest_reading = node_readings[0] if node_readings else None
    node_health = {node.id: node.health for node in farm.nodes}

    active_alerts = list(db.execute(
        select(Alert)
        .where(Alert.farm_id == farm.id, Alert.resolved.is_(False))
        .order_by(Alert.created_at.desc())
    ).scalars())

    conversation = list(db.execute(
        select(Conversation)
        .where(Conversation.farm_id == farm.id)
        .order_by(Conversation.timestamp.desc())
        .limit(RECENT_CONVERSATION)
    ).scalars())
    conversation.reverse()  # oldest first for natural reading order

    latest_anomaly = db.execute(
        select(AnomalyScore).where(AnomalyScore.farm_id == farm.id)
        .order_by(AnomalyScore.created_at.desc()).limit(1)
    ).scalar_one_or_none()

    return FarmContext(
        farmer=farm.farmer,
        farm=farm,
        latest=recent[0] if recent else None,
        recent=recent,
        latest_reading=latest_reading,
        active_alerts=active_alerts,
        conversation=conversation,
        trends=_trends(recent),
        latest_anomaly=latest_anomaly,
        node_readings=node_readings,
        node_health=node_health,
    )
