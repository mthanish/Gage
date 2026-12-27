"""Observation service: merge the phone's image and the ESP32's sensor reading
into ONE observation per capture, and decide when an AI summary is worth making.

This is the only place hardware data meets the AI facade. The node routers call
this service; they never import AI providers directly, keeping AI independent of
hardware (Observation -> AI stays a one-way pipeline). Images are stored as field
records only; nothing analyses them.

Merge strategy: an incoming image/sensor reading is folded into the most recent
observation from the same node that is still missing that modality and is within
`merge_window_seconds`; otherwise a fresh observation is started.

Summary trigger: a reading that raises a NEW alert, or the farm's newest summary
being older than SUMMARY_INTERVAL_MINUTES (default 60). Not every reading: the
ESP32 posts every 30 s. Alerts alone are not enough because they de-duplicate
while open and are never auto-resolved, so each type fires only once. The
summary runs in a background thread after the response is sent, never inside
the sensor request.
"""
import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.ai import claim_check, summarize_observation
from backend.config import get_settings
from backend.database import SessionLocal
from backend.dataset.service import DatasetService
from backend.models import Alert, Farm, Node, Observation, SensorReading
from backend.schemas import SensorIn
from backend.services import alerts
from backend.telemetry_time import capture_age_seconds, is_fresh, utc_naive, utc_now

logger = logging.getLogger("gage.observation_service")


def _build_dataset_entry(db: Session, obs: Observation) -> None:
    """Feed the observation to the Dataset Builder. Best-effort: a dataset hiccup
    must never break observation ingest."""
    try:
        DatasetService.build_from_observation(db, obs)
    except Exception:
        # Ingest itself has already committed; recover this session if the
        # optional dataset side-effect failed.
        db.rollback()
        logger.exception("dataset entry build failed for observation %s", obs.id)

_IMAGE_DIR = Path(get_settings().image_dir)
_IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def _age_seconds(dt: datetime | None) -> float | None:
    return capture_age_seconds(dt) if dt is not None else None


def _mergeable(db: Session, node_id: str, adding: str, captured_at: datetime) -> Observation | None:
    """Match by capture time, not arrival time; never merge unknown-time samples."""
    window = timedelta(seconds=get_settings().merge_window_seconds)
    candidates = list(db.execute(select(Observation).where(
        Observation.node_id == node_id,
        Observation.timestamp >= captured_at - window,
        Observation.timestamp <= captured_at + window,
        or_(Observation.sensor_timestamp_quality.is_(None),
            Observation.sensor_timestamp_quality != "unknown"),
    )).scalars())
    for obs in sorted(candidates, key=lambda o: (
        abs((utc_naive(o.timestamp) - captured_at).total_seconds()), o.id
    )):
        if adding == "image" and obs.image_path is None:
            return obs
        if adding == "sensors" and obs.sensor_timestamp_quality is None and all(
            v is None for v in (obs.temperature, obs.humidity, obs.soil_moisture)
        ):
            linked = db.execute(select(SensorReading.id).where(
                SensorReading.observation_id == obs.id
            ).limit(1)).scalar_one_or_none()
            if linked is None:
                return obs
    return None


def _obs_context(obs: Observation, farm: Farm | None, open_alerts: list[str]) -> str:
    def fmt(v: float | None, unit: str) -> str:
        return f"{v}{unit}" if v is not None else "n/a"

    return (
        f"Farm: {farm.name if farm else obs.farm_id}\n"
        f"- Temperature: {fmt(obs.temperature, ' C')}\n"
        f"- Humidity: {fmt(obs.humidity, ' %')}\n"
        f"- Soil moisture: {fmt(obs.soil_moisture, ' %')}\n"
        f"- Active alerts: {'; '.join(open_alerts) or 'none'}"
    )


def summary_due(db: Session, obs: Observation, raised: list[Alert]) -> bool:
    """Whether this sensor observation should get an AI summary (see module doc)."""
    if obs.sensor_timestamp_quality == "unknown":
        return False
    if all(v is None for v in (obs.temperature, obs.humidity, obs.soil_moisture)):
        return False
    if obs.ai_summary:
        return False
    if raised:
        return True
    last = db.execute(
        select(Observation.timestamp)
        .where(Observation.farm_id == obs.farm_id, Observation.ai_summary.is_not(None))
        .order_by(Observation.timestamp.desc()).limit(1)
    ).scalar_one_or_none()
    age = _age_seconds(last)
    return age is None or age >= get_settings().summary_interval_minutes * 60


_summarizing: set[int] = set()   # farm ids with a summary in flight
_summarizing_lock = threading.Lock()


def generate_summary(observation_id: str, session_factory=SessionLocal) -> None:
    """Background task: summarise one observation with its own DB session.

    One in flight per farm, so readings arriving during a slow generation do not
    queue duplicates. A model failure saves nothing and is logged — a summary is
    never replaced by an error message.
    """
    with session_factory() as db:
        obs = db.get(Observation, observation_id)
        if obs is None or obs.ai_summary:
            return
        farm_id = obs.farm_id
        with _summarizing_lock:
            if farm_id in _summarizing:
                return
            _summarizing.add(farm_id)
        try:
            farm = db.get(Farm, farm_id)
            language = farm.farmer.language if farm and farm.farmer else "en"
            open_alerts = [a.message for a in db.execute(
                select(Alert).where(Alert.farm_id == farm_id, Alert.resolved.is_(False))
            ).scalars()]
            context = _obs_context(obs, farm, open_alerts)
            text = summarize_observation(context, language)
            chk = claim_check.check(text, context, language)
            # The farmer sees the summary (+ the soft note if flagged); QA details go to the log.
            obs.ai_summary = f"{chk.answer}\n\n{chk.note}" if chk.note else chk.answer
            if chk.review:
                logger.info("observation %s summary QA review: %s", obs.id, chk.review)
            db.commit()
            db.refresh(obs)
            _build_dataset_entry(db, obs)
            logger.info("AI summary generated for observation %s", obs.id)
        except Exception:
            db.rollback()
            logger.exception("AI summary failed for observation %s; nothing saved", observation_id)
        finally:
            with _summarizing_lock:
                _summarizing.discard(farm_id)


def ingest_image(
    db: Session,
    node,
    image_bytes: bytes,
    filename: str | None,
    gps_lat: float | None,
    gps_long: float | None,
    timestamp: datetime | None,
) -> Observation:
    captured_at = utc_naive(timestamp) if timestamp is not None else utc_now()
    obs = _mergeable(db, node.id, "image", captured_at)
    if obs is None:
        obs = Observation(
            id=uuid.uuid4().hex, farm_id=node.farm_id, node_id=node.id,
            timestamp=captured_at,
        )
        db.add(obs)
        db.flush()

    suffix = Path(filename or "").suffix or ".jpg"
    dest = _IMAGE_DIR / f"{obs.id}{suffix}"
    dest.write_bytes(image_bytes)
    obs.image_path = dest.as_posix()
    if gps_lat is not None:
        obs.gps_lat = gps_lat
    if gps_long is not None:
        obs.gps_long = gps_long

    db.commit()
    db.refresh(obs)
    _build_dataset_entry(db, obs)
    logger.info("image merged into observation %s (node=%s)", obs.id, node.id)
    return obs


class ReadingConflict(ValueError):
    """The same device-generated ID was reused for different content."""


@dataclass(frozen=True)
class SensorIngestResult:
    observation: Observation
    reading: SensorReading
    raised: list[Alert]
    is_new: bool
    is_live: bool


def _existing_reading(db: Session, node_id: str, reading_id: str | None) -> SensorReading | None:
    if reading_id is None:
        return None
    return db.execute(select(SensorReading).where(
        SensorReading.node_id == node_id, SensorReading.reading_id == reading_id
    )).scalar_one_or_none()


def _retry_result(db: Session, reading: SensorReading, req: SensorIn) -> SensorIngestResult:
    if any(getattr(reading, field) != getattr(req, field)
           for field in ("temperature", "humidity", "soil_moisture", "battery", "timestamp_quality")):
        raise ReadingConflict("reading_id already exists with different sensor values")
    if req.timestamp is not None and utc_naive(reading.timestamp) != req.timestamp:
        raise ReadingConflict("reading_id already exists with a different capture timestamp")
    obs = db.get(Observation, reading.observation_id)
    if obs is None:
        raise RuntimeError("existing reading has no observation")
    return SensorIngestResult(obs, reading, [], is_new=False, is_live=False)


def ingest_sensor_sample(db: Session, node: Node, req: SensorIn) -> SensorIngestResult:
    """Persist a sample once; old clients can still omit the ID and timestamp."""
    existing = _existing_reading(db, node.id, req.reading_id)
    if existing is not None:
        return _retry_result(db, existing, req)

    received_at = utc_now()
    captured_at = req.timestamp or received_at
    quality = req.timestamp_quality
    # PostgreSQL row lock; SQLite serializes writes at flush. The unique index
    # independently prevents races on reading_id.
    db.execute(select(Node.id).where(Node.id == node.id).with_for_update())
    reading = SensorReading(
        node_id=node.id, farm_id=node.farm_id,
        temperature=req.temperature, humidity=req.humidity,
        soil_moisture=req.soil_moisture, battery=req.battery,
        timestamp=captured_at, received_at=received_at, reading_id=req.reading_id,
        timestamp_quality=quality,
    )
    db.add(reading)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        existing = _existing_reading(db, node.id, req.reading_id)
        if existing is None:
            raise
        return _retry_result(db, existing, req)

    newer = db.execute(select(SensorReading.id).where(
        SensorReading.node_id == node.id, SensorReading.id != reading.id,
        or_(SensorReading.timestamp_quality.is_(None), SensorReading.timestamp_quality != "unknown"),
        SensorReading.timestamp > captured_at,
    ).limit(1)).scalar_one_or_none()
    live = quality != "unknown" and newer is None and is_fresh(
        captured_at, get_settings().sensor_fresh_seconds, received_at
    )
    obs = None if quality == "unknown" else _mergeable(db, node.id, "sensors", captured_at)
    if obs is None:
        obs = Observation(id=uuid.uuid4().hex, farm_id=node.farm_id,
                          node_id=node.id, timestamp=captured_at)
        db.add(obs)
        db.flush()
    obs.temperature, obs.humidity, obs.soil_moisture = req.temperature, req.humidity, req.soil_moisture
    obs.sensor_timestamp = captured_at if quality != "unknown" else None
    obs.sensor_timestamp_quality = quality
    reading.observation_id = obs.id
    db.flush()
    raised = alerts.evaluate_reading(db, reading) if live else []
    db.commit()
    db.refresh(obs)
    db.refresh(reading)
    # Historical labels must not accidentally incorporate today's active alerts.
    if live:
        _build_dataset_entry(db, obs)
    logger.info("sensor sample stored: %s node=%s live=%s", obs.id, node.id, live)
    return SensorIngestResult(obs, reading, raised, is_new=True, is_live=live)


def ingest_sensors(db: Session, node: Node, temperature: float | None,
                   humidity: float | None, soil_moisture: float | None,
                   battery: float | None, timestamp: datetime | None,
                   reading_id: str | None = None, timestamp_quality: str | None = None
                   ) -> tuple[Observation, SensorReading, list[Alert]]:
    """Compatibility helper for scripts that call the service directly."""
    r = ingest_sensor_sample(db, node, SensorIn(
        temperature=temperature, humidity=humidity, soil_moisture=soil_moisture,
        battery=battery, timestamp=timestamp, reading_id=reading_id,
        timestamp_quality=timestamp_quality,
    ))
    return r.observation, r.reading, r.raised
