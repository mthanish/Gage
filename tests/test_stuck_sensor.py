"""Stuck-sensor rule (backend/services/stuck_sensor.py): a value unchanged for longer than
its channel's window (temperature 1 h, humidity 30 min, soil moisture 12 h).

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
from backend.services.stuck_sensor import MAX_GAP_MINUTES, STUCK_HOURS, check, trailing_run  # noqa: E402

T0 = datetime(2026, 10, 17, 6, 0)


def series(minutes, temps=None, hums=None, soils=None):
    """Readings at the given minute offsets; channels that aren't given keep changing."""
    n = len(minutes)
    temps = temps if temps is not None else [20.0 + i * 0.1 for i in range(n)]
    hums = hums if hums is not None else [60.0 + i * 0.1 for i in range(n)]
    soils = soils if soils is not None else [30.0 + i for i in range(n)]
    return [SimpleNamespace(timestamp=T0 + timedelta(minutes=m), temperature=t, humidity=h, soil_moisture=s)
            for m, t, h, s in zip(minutes, temps, hums, soils)]


def every(step_min, until_min):
    return [i * step_min for i in range(int(until_min // step_min) + 1)]


def by_channel(result):
    return {c["channel"]: c for c in result}


def test_windows_are_the_measured_ones():
    # test_runs/flybrain/part9_stuck_durations.json: under 2 % of normal readings flagged
    assert STUCK_HOURS == {"temperature": 1.0, "humidity": 0.5, "soil_moisture": 12.0}
    assert MAX_GAP_MINUTES == 60


def test_trailing_run():
    assert trailing_run([]) == (None, 0)
    assert trailing_run([1, 2, 3]) == (3, 1)
    assert trailing_run([5, 1, 1, 1]) == (1, 3)
    assert trailing_run([1, 1, None]) == (None, 0)
    assert trailing_run([1, None, 1, 1]) == (1, 2)


def test_temperature_unchanged_for_an_hour_is_flagged():
    m = every(0.5, 61)                                  # a reading every 30 s for 61 minutes
    t = by_channel(check(series(m, temps=[25.5] * len(m))))["temperature"]
    assert t["stuck"] and t["value"] == 25.5 and t["unchanged_hours"] >= 1.0
    assert t["since"] == T0 and t["window_hours"] == 1.0


def test_temperature_unchanged_for_59_minutes_is_not():
    m = every(0.5, 59)
    assert not by_channel(check(series(m, temps=[25.5] * len(m))))["temperature"]["stuck"]


def test_humidity_window_is_30_minutes():
    m = every(0.5, 31)
    assert by_channel(check(series(m, hums=[80.0] * len(m))))["humidity"]["stuck"]
    m = every(0.5, 29)
    assert not by_channel(check(series(m, hums=[80.0] * len(m))))["humidity"]["stuck"]


def test_soil_holding_steady_for_11_hours_is_normal_12_is_flagged():
    m = every(10, 11 * 60)                              # every 10 minutes, no gap over an hour
    assert not by_channel(check(series(m, soils=[42.0] * len(m))))["soil_moisture"]["stuck"]
    m = every(10, 12 * 60)
    s = by_channel(check(series(m, soils=[42.0] * len(m))))["soil_moisture"]
    assert s["stuck"] and s["unchanged_hours"] == 12.0


def test_a_reporting_gap_starts_the_count_again():
    # 40 min, a 2-hour gap, 40 min: never an hour of continuous reporting
    m = every(1, 40) + [160 + x for x in every(1, 40)]
    t = by_channel(check(series(m, temps=[25.5] * len(m))))["temperature"]
    assert not t["stuck"] and t["since"] == T0 + timedelta(minutes=160)


def test_a_gap_within_the_limit_does_not():
    m = every(1, 30) + [30 + 50 + x for x in every(1, 30)]   # a 50-minute gap
    assert by_channel(check(series(m, temps=[25.5] * len(m))))["temperature"]["stuck"]


def test_a_missing_value_breaks_a_run():
    m = every(1, 90)
    temps = [25.5] * len(m)
    temps[45] = None
    t = by_channel(check(series(m, temps=temps)))["temperature"]
    assert not t["stuck"] and t["since"] == T0 + timedelta(minutes=46)


def test_only_the_latest_run_counts():
    m = every(1, 120)
    temps = [25.5] * 100 + [26.0 + i * 0.1 for i in range(len(m) - 100)]
    assert not by_channel(check(series(m, temps=temps)))["temperature"]["stuck"]


def test_channels_are_checked_independently():
    m = every(1, 70)
    r = by_channel(check(series(m, temps=[25.5] * len(m))))
    assert r["temperature"]["stuck"]
    assert not r["humidity"]["stuck"] and not r["soil_moisture"]["stuck"]


def test_equality_is_exact():
    m = every(1, 70)
    temps = [25.5] * (len(m) - 1) + [25.50001]
    assert not by_channel(check(series(m, temps=temps)))["temperature"]["stuck"]


def test_no_readings_and_one_reading():
    assert all(not c["stuck"] and c["run"] == 0 for c in check([]))
    assert all(not c["stuck"] for c in check(series([0])))


# --- the database query and API payload, on a private in-memory database -------------------

@pytest.fixture
def db():
    from backend.database import Base
    from backend.models import SensorReading  # noqa: F401  (registers the table)

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=[Base.metadata.tables["sensor_readings"]])
    with Session(engine) as s:
        yield s


def add(db, node, farm, temps, start=T0, step_min=1):
    from backend.models import SensorReading

    for i, t in enumerate(temps):
        db.add(SensorReading(node_id=node, farm_id=farm, timestamp=start + timedelta(minutes=i * step_min),
                             temperature=t, humidity=60.0 + i * 0.1, soil_moisture=30.0 + i))
    db.commit()


def test_status_per_node_and_only_this_farm(db):
    add(db, "node-a", 1, [24.0] * 70)                       # temperature unchanged 69 minutes
    add(db, "node-b", 1, [20.0 + i * 0.1 for i in range(70)])
    add(db, "node-x", 2, [30.0] * 70)                       # another farm: never shown for farm 1
    st = stuck_sensor.status(db, 1)
    assert [n["node_id"] for n in st["nodes"]] == ["node-a", "node-b"]
    assert st["any_stuck"] and [(c["node_id"], c["channel"]) for c in st["stuck"]] == [("node-a", "temperature")]
    assert "temperature 1 hour" in st["rule"] and "soil moisture 12 hours" in st["rule"]
    assert "humidity 30 minutes" in st["rule"]
    assert st["window_hours"] == STUCK_HOURS


def test_status_reads_readings_in_time_order(db):
    # inserted out of order: the rule must look at time order, not insertion order
    add(db, "node-a", 1, [22.0] * 70, start=T0 + timedelta(hours=1))
    add(db, "node-a", 1, [10.0 + i for i in range(5)], start=T0 + timedelta(minutes=50))
    t = next(c for c in stuck_sensor.status(db, 1)["nodes"][0]["channels"] if c["channel"] == "temperature")
    assert t["stuck"] and t["since"] == T0 + timedelta(hours=1)


def test_status_looks_back_only_as_far_as_the_longest_window(db):
    add(db, "node-a", 1, [20.0 + i * 0.1 for i in range(3)], start=T0)                  # far in the past
    add(db, "node-a", 1, [21.0 + i * 0.1 for i in range(10)], start=T0 + timedelta(days=2))
    assert stuck_sensor.status(db, 1)["nodes"][0]["readings_checked"] == 10


def test_status_with_no_readings(db):
    st = stuck_sensor.status(db, 1)
    assert st["nodes"] == [] and not st["any_stuck"]


def test_it_is_status_only(db):
    code = (ROOT / "backend/services/stuck_sensor.py").read_text(encoding="utf-8").split('"""', 2)[2]
    assert "alerts" not in code, "the rule must never raise alerts"
    assert "raises no alert" in stuck_sensor.status(db, 1)["note"]


def test_the_endpoint_is_registered_next_to_flybrain():
    from backend.routers import farm_intel

    paths = {r.path for r in farm_intel.router.routes}
    assert any(p.endswith("/{farm_id}/stuck-sensors") for p in paths)
    assert any(p.endswith("/{farm_id}/anomaly") for p in paths)


def test_dashboard_shows_it_as_its_own_card():
    js = (ROOT / "frontend/js/dashboard.js").read_text(encoding="utf-8")
    assert "function stuckSensorCard(" in js and "/stuck-sensors" in js
    assert "${stuckSensorCard(stuck)}" in js and "${flyBrainCard(fb)}" in js
    fly = js.split("function flyBrainCard(")[1].split("// Stuck-sensor rule")[0].split("\nfunction ")[0]
    assert "stuck" not in fly.lower()
    assert "no alerts" in js.split("function stuckSensorCard(")[1].split("\nfunction ")[0]
