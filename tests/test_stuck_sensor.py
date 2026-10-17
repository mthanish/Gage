"""Stuck-sensor rule (backend/services/stuck_sensor.py): 12 identical readings in a row.

    python -m pytest tests/test_stuck_sensor.py -q
No server, no GPU and no environment changes: the rule is checked as a pure function,
and the database query on its own in-memory SQLite (so it can't redirect the database
that tests/test_flybrain_real.py sets up).
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services import stuck_sensor  # noqa: E402
from backend.services.stuck_sensor import STUCK_RUN, check, trailing_run  # noqa: E402

T0 = datetime(2026, 10, 17, 6, 0)


def readings(temps, hums=None, soils=None):
    n = len(temps)
    hums = hums if hums is not None else [60.0 + i * 0.1 for i in range(n)]
    soils = soils if soils is not None else [40.0 + i for i in range(n)]
    return [SimpleNamespace(timestamp=T0 + timedelta(minutes=i), temperature=t, humidity=h, soil_moisture=s)
            for i, (t, h, s) in enumerate(zip(temps, hums, soils))]


def by_channel(result):
    return {c["channel"]: c for c in result}


def test_rule_is_twelve_in_a_row():
    assert STUCK_RUN == 12


def test_trailing_run():
    assert trailing_run([]) == (None, 0)
    assert trailing_run([1, 2, 3]) == (3, 1)
    assert trailing_run([5, 1, 1, 1]) == (1, 3)
    assert trailing_run([1, 1, None]) == (None, 0)
    assert trailing_run([1, None, 1, 1]) == (1, 2), "a missing reading breaks the run"


def test_twelve_identical_readings_are_flagged():
    r = by_channel(check(readings([20.0, 21.0] + [25.5] * 12)))
    t = r["temperature"]
    assert t["stuck"] and t["run"] == 12 and t["value"] == 25.5
    assert t["since"] == T0 + timedelta(minutes=2), "since = the first reading of the run"
    assert not r["humidity"]["stuck"] and not r["soil_moisture"]["stuck"]


def test_eleven_identical_readings_are_not():
    t = by_channel(check(readings([20.0] + [25.5] * 11)))["temperature"]
    assert not t["stuck"] and t["run"] == 11


def test_only_the_latest_run_counts():
    # stuck earlier, moving again now: not flagged
    t = by_channel(check(readings([25.5] * 20 + [26.0])))["temperature"]
    assert not t["stuck"] and t["run"] == 1


def test_a_gap_breaks_a_run():
    t = by_channel(check(readings([25.5] * 6 + [None] + [25.5] * 6)))["temperature"]
    assert not t["stuck"] and t["run"] == 6


def test_channels_are_checked_independently():
    r = by_channel(check(readings([20.0 + i for i in range(14)], soils=[33.0] * 14)))
    assert r["soil_moisture"]["stuck"] and r["soil_moisture"]["run"] == 14
    assert not r["temperature"]["stuck"]


def test_equality_is_exact():
    t = by_channel(check(readings([25.5] * 11 + [25.50001])))["temperature"]
    assert not t["stuck"]


def test_no_readings():
    assert all(not c["stuck"] and c["run"] == 0 for c in check([]))


# --- the database query and API payload, on a private in-memory database -------------------

@pytest.fixture
def db():
    from backend.database import Base
    from backend.models import SensorReading  # noqa: F401  (registers the table)

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=[Base.metadata.tables["sensor_readings"]])
    with Session(engine) as s:
        yield s


def add(db, node, farm, temps, soils=None, start=T0):
    from backend.models import SensorReading

    soils = soils or [40.0 + i for i in range(len(temps))]
    for i, (t, s) in enumerate(zip(temps, soils)):
        db.add(SensorReading(node_id=node, farm_id=farm, timestamp=start + timedelta(minutes=i),
                             temperature=t, humidity=60.0 + i * 0.1, soil_moisture=s))
    db.commit()


def test_status_per_node_and_only_this_farm(db):
    add(db, "node-a", 1, [24.0] * 15)                      # stuck temperature
    add(db, "node-b", 1, [20.0 + i for i in range(15)])     # fine
    add(db, "node-x", 2, [30.0] * 15)                       # another farm: never shown for farm 1
    st = stuck_sensor.status(db, 1)
    assert [n["node_id"] for n in st["nodes"]] == ["node-a", "node-b"]
    assert st["any_stuck"] and [(c["node_id"], c["channel"], c["run"]) for c in st["stuck"]] == [
        ("node-a", "temperature", 15)]
    assert "12 readings in a row" in st["rule"]
    assert st["run_length"] == 12


def test_status_reads_the_latest_readings_in_time_order(db):
    # inserted out of order: the rule must look at time order, not insertion order
    add(db, "node-a", 1, [22.0] * 12, start=T0 + timedelta(hours=1))
    add(db, "node-a", 1, [10.0 + i for i in range(5)], start=T0)
    st = stuck_sensor.status(db, 1)
    t = next(c for c in st["nodes"][0]["channels"] if c["channel"] == "temperature")
    assert t["stuck"] and t["run"] == 12 and t["since"] == T0 + timedelta(hours=1)


def test_status_with_no_readings(db):
    st = stuck_sensor.status(db, 1)
    assert st["nodes"] == [] and not st["any_stuck"]


def test_a_run_longer_than_the_lookback_says_at_least(db, monkeypatch):
    monkeypatch.setattr(stuck_sensor, "LOOKBACK", 20)
    add(db, "node-a", 1, [24.0] * 30)
    t = next(c for c in stuck_sensor.status(db, 1)["nodes"][0]["channels"] if c["channel"] == "temperature")
    assert t["stuck"] and t["run"] == 20 and t["run_is_at_least"]


def test_the_endpoint_is_registered_next_to_flybrain():
    from backend.routers import farm_intel

    paths = {r.path for r in farm_intel.router.routes}
    assert any(p.endswith("/{farm_id}/stuck-sensors") for p in paths)
    assert any(p.endswith("/{farm_id}/anomaly") for p in paths)


def test_dashboard_shows_it_as_its_own_card():
    js = (ROOT / "frontend/js/dashboard.js").read_text(encoding="utf-8")
    assert "function stuckSensorCard(" in js and "/stuck-sensors" in js
    assert "${stuckSensorCard(stuck)}" in js and "${flyBrainCard(fb)}" in js
    # its own section, not a line inside the FlyBrain card
    fly = js.split("function flyBrainCard(")[1].split("// Stuck-sensor rule")[0].split("\nfunction ")[0]
    assert "stuck" not in fly.lower()
