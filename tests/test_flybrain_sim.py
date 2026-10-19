"""FlyBrain weather simulation (backend/services/flybrain_sim.py, /api/flybrain/*), with a fake worker.

    python -m pytest tests/test_flybrain_sim.py -q
No GPU, no ERA5 file: the daily rows, the reference baseline and the worker's scores are fakes.
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.services import anomaly, flybrain_sim  # noqa: E402

THR = 0.25


def day(d, temp=25.0, hum=70.0, soil=30.0):
    return {"date": d, "temperature": temp, "humidity": hum, "soil_moisture": soil}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    start = date(2024, 1, 1)
    # realistic day-to-day spread (temperature SD 3 C, humidity SD 15 %), so "which channel
    # departs most" is measured against a real baseline, not a constant one
    rows = [day(start + timedelta(days=i), temp=22.0 if i % 2 else 28.0, hum=55.0 if i % 2 else 85.0)
            for i in range(60)]
    rows[40] = day(rows[40]["date"], temp=41.5, hum=12.0)            # a hot, dry afternoon
    monkeypatch.setattr(flybrain_sim, "_data", {p: list(rows) for p in flybrain_sim.PLACES})
    monkeypatch.setattr(flybrain_sim, "_ref", {
        "mean": None, "std": None, "threshold": THR, "percentile": 99.0,
        "mins": {"temperature": 10.0, "humidity": 5.0, "soil_moisture": 10.0},
        "maxs": {"temperature": 42.0, "humidity": 100.0, "soil_moisture": 50.0}})
    calls = []

    def worker(fn, spec, mean, std, readings):
        assert fn == "score_many_live" and spec[3] == "B"               # real graph spec, mapping B
        calls.append(readings)
        # hotter normalised temperature -> higher score; the 41.5 C day lands above THR
        return [0.1 + 0.2 * r["temperature"] for r in readings]
    monkeypatch.setattr(anomaly, "_in_worker", worker)
    monkeypatch.setattr(flybrain_sim.get_settings(), "flybrain_reference_cache_dir", str(tmp_path))
    return {"rows": rows, "calls": calls, "tmp": tmp_path}


def test_quiet_window_no_alert(fake):
    r = flybrain_sim.simulate("Mandya", date(2024, 1, 1), date(2024, 1, 7))
    assert len(r["days"]) == 7 and r["anomalous_days"] == [] and r["alert"]["fired"] is False
    assert r["threshold"] == THR and "not a score threshold" in r["about_0_7"]


def test_hot_day_fires_a_simulated_alert_never_stored(fake):
    r = flybrain_sim.simulate("Mudhol", date(2024, 2, 7), date(2024, 2, 13))
    assert r["anomalous_days"] == ["2024-02-10"] and r["max_score_date"] == "2024-02-10"
    a = r["alert"]
    assert a["fired"] and a["simulated"] and a["stored"] is False
    assert a["message"].startswith("FlyBrain detected unusual field conditions: high temperature anomaly "
                                   "on 2024-02-10 at Mudhol.")
    assert "above Gage's 40 C heat-stress line: risk of heat stress to the sugarcane crop" in a["message"]
    hot = next(d for d in r["days"] if d["date"] == "2024-02-10")
    assert hot["above_threshold"] and hot["above_0_7"] is (hot["score"] > 0.7)


def test_readings_are_normalised_to_the_reference_range(fake):
    flybrain_sim.simulate("Mandya", date(2024, 1, 1), date(2024, 1, 1))
    assert fake["calls"][0] == [{"temperature": (28.0 - 10) / 32, "humidity": (85.0 - 5) / 95,
                                 "soil_moisture": (30.0 - 10) / 40}]


@pytest.mark.parametrize("place, start, end, msg", [
    ("Hassan", date(2024, 1, 1), date(2024, 1, 2), "unknown place"),
    ("Mandya", date(2024, 1, 5), date(2024, 1, 1), "before start_date"),
    ("Mandya", date(2024, 1, 1), date(2024, 2, 15), "at most 31 days"),
    ("Mandya", date(2023, 12, 1), date(2023, 12, 3), "covers"),
])
def test_bad_input(fake, place, start, end, msg):
    with pytest.raises(flybrain_sim.SimulationError, match=msg):
        flybrain_sim.simulate(place, start, end)


def test_demo_picks_the_highest_7_day_window_across_places(fake):
    spec = list(flybrain_sim._spec())
    for place, peak in (("Mandya", 20), ("Belagavi", 45)):
        days = [[str(date(2024, 1, 1) + timedelta(days=i)), 0.9 if peak <= i < peak + 7 else 0.1] for i in range(60)]
        flybrain_sim.scan_path(place).write_text(json.dumps({"place": place, "threshold": THR, "spec": spec,
                                                             "days": days}), encoding="utf-8")
    r = flybrain_sim.demo_window()
    assert r["place"] in ("Mandya", "Belagavi") and r["window_choice"]["window_mean_score_in_scan"] == 0.9
    assert (date.fromisoformat(r["end_date"]) - date.fromisoformat(r["start_date"])).days == 6
    assert r["window_choice"]["places_not_scanned"] == ["Mudhol"]
    only = flybrain_sim.demo_window("Belagavi")
    assert only["place"] == "Belagavi" and only["start_date"] == str(date(2024, 1, 1) + timedelta(days=45))


def test_demo_without_a_scan_says_how_to_make_one(fake):
    with pytest.raises(flybrain_sim.SimulationUnavailable, match="era5_daily_scan.py"):
        flybrain_sim.demo_window()


def test_a_scan_made_with_other_settings_is_ignored(fake):
    flybrain_sim.scan_path("Mandya").write_text(json.dumps({"place": "Mandya", "threshold": THR, "spec": ["other"],
                                                            "days": [["2024-01-01", 0.9]]}), encoding="utf-8")
    with pytest.raises(flybrain_sim.SimulationUnavailable):
        flybrain_sim.demo_window("Mandya")


def test_endpoints_exist_and_need_a_signed_in_farmer():
    from fastapi.testclient import TestClient

    from backend.main import app

    paths = {r.path for r in app.routes}
    assert {"/api/flybrain/simulate", "/api/flybrain/demo"} <= paths
    c = TestClient(app)                       # no `with`: startup (model warm-up) not run
    assert c.post("/api/flybrain/simulate", json={"start_date": "2024-04-24", "end_date": "2024-04-30"}).status_code == 401
    assert c.get("/api/flybrain/demo").status_code == 401
