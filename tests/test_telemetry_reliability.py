"""API regression tests for the ESP32 capture/replay contract (no live AI)."""
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.core.security import create_access_token, hash_node_key
from backend.database import SessionLocal, init_db
from backend.main import app
from backend.models import Alert, Farmer, Farm, Node, SensorReading, Observation
from backend.services import anomaly, observation_service


@pytest.fixture
def telemetry(monkeypatch, tmp_path):
    init_db()
    node_id = uuid.uuid4().hex
    key = uuid.uuid4().hex
    with SessionLocal() as db:
        farmer = Farmer(phone=node_id[:18], password_hash="unused", language="en")
        db.add(farmer)
        db.flush()
        farm = Farm(farmer_id=farmer.id, name="Test field")
        db.add(farm)
        db.flush()
        db.add(Node(id=node_id, farm_id=farm.id, api_key=hash_node_key(key)))
        db.commit()
        owner = {"Authorization": "Bearer " + create_access_token(farmer.id)}
        farm_id = farm.id
    schedules = []
    monkeypatch.setattr(anomaly, "schedule", lambda *args: schedules.append(args))
    monkeypatch.setattr(observation_service, "summary_due", lambda *args: False)
    monkeypatch.setattr(observation_service, "_IMAGE_DIR", tmp_path)
    # Without entering lifespan: no retrieval-model downloads or offline worker.
    client = TestClient(app)
    try:
        yield client, {"X-Node-Key": key}, owner, farm_id, node_id, schedules
    finally:
        client.close()


def capture(dt=None, **overrides):
    obj = dict(reading_id=uuid.uuid4().hex,
               timestamp=(dt or datetime.now(timezone.utc)).isoformat(),
               temperature=25, humidity=55, soil_moisture=45,
               battery=None)
    obj.update(overrides)
    return obj


def test_duplicate_capture_is_atomic_and_conflicts_return_409(telemetry):
    client, key, _, _, node_id, schedules = telemetry
    stamp = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=5, minutes=30)))
    payload = capture(stamp, soil_moisture=9)
    first = client.post("/node/sensors", json=payload, headers=key)
    assert first.status_code == 200, first.text
    retry = client.post("/node/sensors", json=payload, headers=key)
    assert retry.status_code == 200 and retry.json()["id"] == first.json()["id"]
    assert client.post("/node/sensors", json=dict(payload, soil_moisture=60), headers=key).status_code == 409
    with SessionLocal() as db:
        result = db.scalars(select(SensorReading).where(SensorReading.node_id == node_id)).all()
        assert len(result) == 1
        assert result[0].timestamp == stamp.astimezone(timezone.utc).replace(tzinfo=None)
        assert result[0].timestamp_quality == "device"
        assert result[0].received_at is not None and result[0].battery is None
        assert len(db.scalars(select(Alert).where(Alert.node_id == node_id, Alert.type == "soil_low")).all()) == 1
        assert len(db.scalars(select(Observation).where(Observation.node_id == node_id)).all()) == 1
    assert len(schedules) == 1


@pytest.mark.parametrize("field,value", [
    ("temperature", 81), ("temperature", -41), ("humidity", -1),
    ("soil_moisture", 101), ("battery", 110), ("humidity", True),
])
def test_invalid_measurement_rejected(telemetry, field, value):
    client, key, _, _, node_id, _ = telemetry
    resp = client.post("/node/sensors", json=capture(**{field: value}), headers=key)
    assert resp.status_code == 422
    with SessionLocal() as db:
        assert not db.scalars(select(SensorReading).where(SensorReading.node_id == node_id)).all()


def test_nonfinite_and_future_rejected(telemetry):
    client, key, _, _, _, _ = telemetry
    for value in ("NaN", "Infinity", "1e400"):
        raw = '{"temperature":' + value + ',"humidity":50}'
        resp = client.post("/node/sensors", content=raw,
                           headers={**key, "Content-Type": "application/json"})
        assert resp.status_code == 422, resp.text
    resp = client.post("/node/sensors", json=capture(datetime.now(timezone.utc) + timedelta(days=1)), headers=key)
    assert resp.status_code == 422


def test_backfill_does_not_change_current_alerts_or_merge_by_upload_time(telemetry):
    client, key, owner, farm, node_id, schedules = telemetry
    now = datetime.now(timezone.utc)
    # Existing dry current field; an old healthy reading must not clear the alert.
    live = client.post("/node/sensors", json=capture(now, soil_moisture=10), headers=key)
    assert live.status_code == 200, live.text
    # Upload a current photo (merges with current reading) then a historic sample.
    image = client.post("/node/image", files={"image": ("photo.jpg", b"small-fixture", "image/jpeg")}, headers=key)
    assert image.status_code == 200 and image.json()["id"] == live.json()["id"]
    historic = client.post("/node/sensors", json=capture(now - timedelta(hours=2), soil_moisture=55), headers=key)
    assert historic.status_code == 200 and historic.json()["id"] != live.json()["id"]
    assert len(schedules) == 1
    summary = client.get(f"/farm/{farm}/summary", headers=owner).json()
    assert summary["sensor_snapshot"]["status"] == "fresh"
    assert summary["sensor_snapshot"]["soil_moisture"] == 10
    with SessionLocal() as db:
        a = db.scalar(select(Alert).where(Alert.node_id == node_id, Alert.type == "soil_low"))
        assert a and not a.resolved


def test_stale_replay_and_unknown_clock_never_make_current_dry_claim(telemetry):
    client, key, owner, farm, _, schedules = telemetry
    old = datetime.now(timezone.utc) - timedelta(hours=1)
    assert client.post("/node/sensors", json=capture(old, soil_moisture=2), headers=key).status_code == 200
    # Phone heartbeat/contact cannot make an old capture current.
    assert client.post("/node/heartbeat", json={"source": "phone"}, headers=key).status_code == 200
    summary = client.get(f"/farm/{farm}/summary", headers=owner).json()
    assert summary["sensor_snapshot"]["status"] == "stale"
    assert summary["sensor_snapshot"]["soil_moisture"] is None
    assert summary["health"]["status"] == "Unknown"
    assert not summary["active_alerts"] and schedules == []
    unknown = dict(reading_id=uuid.uuid4().hex, timestamp_quality="unknown", soil_moisture=0)
    resp = client.post("/node/sensors", json=unknown, headers=key)
    assert resp.status_code == 200 and resp.json()["sensor_timestamp_quality"] == "unknown"
    assert resp.json()["sensor_timestamp"] is None
    again = client.post("/node/sensors", json=unknown, headers=key)
    assert again.json()["id"] == resp.json()["id"]
    summary = client.get(f"/farm/{farm}/summary", headers=owner).json()
    assert summary["sensor_snapshot"]["status"] in ("stale", "unavailable")
    assert summary["sensor_snapshot"]["soil_moisture"] is None
    assert not summary["active_alerts"] and schedules == []


def test_partial_legacy_payload_and_explicit_unknown_battery(telemetry):
    client, key, owner, farm, _, _ = telemetry
    # Legacy no timestamp/ID remains accepted; partial input is not healthy.
    assert client.post("/node/sensors", json={"soil_moisture": 45}, headers=key).status_code == 200
    summary = client.get(f"/farm/{farm}/summary", headers=owner).json()
    assert summary["sensor_snapshot"]["soil_moisture"] == 45
    assert summary["sensor_snapshot"]["status"] == "partial"
    assert summary["health"]["status"] == "Unknown"
    assert client.post("/node/heartbeat", json={"battery": 100}, headers=key).json()["battery"] == 100
    assert client.post("/node/heartbeat", json={"battery": None}, headers=key).json()["battery"] is None
    assert client.get("/node/time").status_code == 401
    assert abs(int(client.get("/node/time", headers=key).text) - time.time()) < 5


def test_modern_zero_is_valid_dry_legacy_zero_is_ambiguous(telemetry):
    client, key, owner, farm, _, _ = telemetry
    assert client.post("/node/sensors", json={"soil_moisture": 0}, headers=key).status_code == 200
    r = client.get(f"/farm/{farm}/summary", headers=owner).json()
    assert not r["active_alerts"] and r["sensor_snapshot"]["soil_moisture"] is None
    assert client.post("/node/sensors", json=capture(soil_moisture=0), headers=key).status_code == 200
    r = client.get(f"/farm/{farm}/summary", headers=owner).json()
    assert r["sensor_snapshot"]["soil_moisture"] == 0
    assert any(a["type"] == "soil_low" for a in r["active_alerts"])



def test_legacy_database_gets_unique_index_without_losing_data(monkeypatch, tmp_path):
    from sqlalchemy import create_engine, inspect, text
    from backend import database
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE sensor_readings (id INTEGER PRIMARY KEY, node_id VARCHAR, timestamp DATETIME)"))
        conn.execute(text("INSERT INTO sensor_readings (id, node_id) VALUES (1, 'legacy-node')"))
    monkeypatch.setattr(database, "engine", engine)
    database.init_db()
    columns = {column["name"] for column in inspect(engine).get_columns("sensor_readings")}
    assert {"reading_id", "received_at", "timestamp_quality"} <= columns
    indexes = {index["name"]: index for index in inspect(engine).get_indexes("sensor_readings")}
    assert indexes["uq_sensor_node_reading_id"]["unique"]
    with engine.connect() as conn:
        assert conn.execute(text("SELECT node_id FROM sensor_readings WHERE id=1")).scalar_one() == "legacy-node"


def test_parallel_retries_do_not_duplicate_readings(telemetry):
    from concurrent.futures import ThreadPoolExecutor
    client, key, _, _, node_id, _ = telemetry
    payload = capture(soil_moisture=10)
    def post(_):
        response = client.post("/node/sensors", headers=key, json=payload)
        assert response.status_code == 200, response.text
        return response.json()["id"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(post, range(4)))
    assert len(set(results)) == 1
    with SessionLocal() as db:
        assert len(db.scalars(select(SensorReading).where(SensorReading.node_id == node_id)).all()) == 1
