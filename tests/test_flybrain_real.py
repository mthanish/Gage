"""FlyBrain on the real MaleCNS graph, as Gage runs it (FLYBRAIN_GRAPH=malecns).

    python -m pytest tests/test_flybrain_real.py -s
Needs the compiled graph (data/malecns_compiled), the cleaned data of the
configured reference baseline (FLYBRAIN_REFERENCE: karnataka_era5 by default,
or radish) and a GPU for reasonable run time. Uses throwaway
databases under a temp folder; the real database is never touched. Results are
also written to test_runs/flybrain/part6_tests.json.
"""
import json
import os
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="gage_flybrain_test_"))
# The database itself is redirected for the whole session by tests/conftest.py (set here
# too late if another test module imported the backend first).
os.environ.update({
    "FLYBRAIN_GRAPH": "malecns",
    "FLYBRAIN_MAPPING": "B", "LLM_PROVIDER": "mock", "SEED_DEMO": "false",
    "JWT_SECRET": "test-secret-" + "x" * 40,
})
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
EVIDENCE = ROOT / "test_runs/flybrain/part6_tests.json"


def _reference_paths():
    from backend.config import get_settings

    s = get_settings()
    raw = s.flybrain_reference_era5_csvs if s.flybrain_reference == "karnataka_era5" else s.flybrain_reference_csv
    return [ROOT / p.strip() for p in raw.split(",")]


NEEDS = [ROOT / "data/malecns_compiled/manifest.json", *_reference_paths()]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDS),
                                reason="real graph or the configured reference data is missing")


def _record(key, value):
    data = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.exists() else {}
    data[key] = value
    EVIDENCE.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")


def _reference_baseline_stats():
    """Median and SD of each channel over the reference's baseline slices (first 50 % of each file)."""
    import csv

    base = []
    for path in _reference_paths():
        with path.open(encoding="utf-8") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: r["t"])
        base += rows[:int(len(rows) * 0.5)]
    out = {}
    for ch in ("temperature", "humidity", "soil_moisture"):
        v = [float(r[ch]) for r in base]
        out[ch] = (statistics.median(v), statistics.pstdev(v))
    return out


def test_normal_not_flagged_and_spike_flagged():
    from backend.database import SessionLocal, init_db
    from backend.models import SensorReading
    from backend.seed import seed_demo
    from backend.services import alerts, anomaly

    init_db()
    st = _reference_baseline_stats()
    normal = {ch: m for ch, (m, _) in st.items()}
    spike = dict(normal, temperature=normal["temperature"] + 6 * st["temperature"][1])
    with SessionLocal() as db:
        seed_demo(db)
        now = datetime.now(timezone.utc).replace(tzinfo=None)   # stored as UTC, like real readings
        rows = []
        for i, vals in enumerate((normal, spike)):
            r = SensorReading(node_id="demo-node-1", farm_id=1, timestamp=now + timedelta(seconds=i), **vals)
            db.add(r)
            rows.append(r)
        db.commit()
        t = time.time()
        s_normal = anomaly.score_reading(db, rows[0])
        s_spike = anomaly.score_reading(db, rows[1])
        db.commit()
        status = anomaly.status(db, 1)
        n_alerts = len(alerts._open(db, "demo-node-1", "anomaly"))
        s_normal, s_spike = ({k: getattr(s, k) for k in ("score", "threshold", "is_anomalous", "graph")}
                             for s in (s_normal, s_spike))
    anomaly.shutdown()
    s_normal, s_spike = SimpleNamespace(**s_normal), SimpleNamespace(**s_spike)
    result = {"normal_reading": normal, "spike_reading": spike,
              "normal_score": s_normal.score, "spike_score": s_spike.score, "threshold": s_normal.threshold,
              "normal_flagged": s_normal.is_anomalous, "spike_flagged": s_spike.is_anomalous,
              "open_anomaly_alerts_after": n_alerts,
              "graph": s_normal.graph, "baseline_source": status["baseline_source"],
              "baseline_source_description": status["baseline_source_description"],
              "mapping": status["mapping"], "alerts": status["alerts"], "seconds": round(time.time() - t, 1)}
    _record("normal_and_spike", result)
    print(json.dumps(result, indent=1, default=str))
    assert s_normal.graph.startswith("malecns")
    from backend.config import get_settings

    assert status["baseline_source"] == f"reference_{get_settings().flybrain_reference}"
    assert not s_normal.is_anomalous
    assert s_spike.is_anomalous
    # On a reference baseline the score is shown but never alerts.
    assert n_alerts == 0
    assert not status["alerts"]["enabled"] and "reference baseline" in status["alerts"]["reason"]


def test_own_baseline_turns_alerts_on():
    """A farm with 2000+ clean normal readings over 14+ days gets its own baseline, and then
    a temperature far outside its range (max + 6 SD) raises an anomaly alert. Readings: the first rows of the cleaned
    radish baseline slice that pass Gage's normal rule, re-timed every 10 minutes from
    2026-10-01 (after the bench-test cutoff)."""
    import csv

    from backend.core.security import generate_api_key
    from backend.database import SessionLocal, init_db
    from backend.models import Farm, Farmer, Node, SensorReading
    from backend.services import alerts, anomaly

    init_db()
    with (ROOT / "data/public/clean/radish.csv").open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["t"])
    vals = [{c: float(r[c]) for c in ("temperature", "humidity", "soil_moisture")} for r in rows]
    vals = [v for v in vals if v["humidity"] <= 85 and v["soil_moisture"] >= 20 and v["temperature"] <= 40][:2100]
    t0 = datetime(2026, 10, 1, 12, 0)
    sd = statistics.pstdev(v["temperature"] for v in vals)
    with SessionLocal() as db:
        farmer = Farmer(phone="7777777777", password_hash="x", name="Own baseline", language="en")
        db.add(farmer)
        db.flush()
        farm = Farm(farmer_id=farmer.id, name="Own baseline farm", crop_type="sugarcane")
        db.add(farm)
        db.flush()
        db.add(Node(id="own-node", farm_id=farm.id, api_key=generate_api_key()))
        for i, v in enumerate(vals):
            db.add(SensorReading(node_id="own-node", farm_id=farm.id, timestamp=t0 + timedelta(minutes=10 * i), **v))
        last = vals[-1]
        # Clearly outside the farm's own range: the baseline's highest temperature + 6 SD. (A
        # +6 SD spike on the last reading stayed inside the range, scored within 0.0017 of the
        # threshold and flipped between runs with GPU summation order: 18 October.)
        hot = max(v["temperature"] for v in vals) + 6 * sd
        spike = SensorReading(node_id="own-node", farm_id=farm.id, timestamp=t0 + timedelta(minutes=10 * len(vals)),
                              **dict(last, temperature=hot))
        db.add(spike)
        db.commit()
        t = time.time()
        s_spike = anomaly.score_reading(db, spike)
        db.commit()
        status = anomaly.status(db, farm.id)
        n_alerts = len(alerts._open(db, "own-node", "anomaly"))
        s_spike = SimpleNamespace(**{k: getattr(s_spike, k) for k in ("score", "threshold", "is_anomalous")})
    anomaly.shutdown()
    result = {"readings": len(vals), "days": round(10 * len(vals) / 1440, 1), "spike_temperature": hot,
              "spike_score": s_spike.score, "threshold": s_spike.threshold, "spike_flagged": s_spike.is_anomalous,
              "open_anomaly_alerts_after": n_alerts, "baseline_source": status["baseline_source"],
              "alerts": status["alerts"], "seconds": round(time.time() - t, 1)}
    _record("own_baseline_alerts", result)
    print(json.dumps(result, indent=1, default=str))
    assert status["baseline_source"] == "farm"
    assert status["alerts"]["enabled"]
    assert s_spike.is_anomalous and n_alerts == 1


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_upload_p95_under_150ms_while_flybrain_scores():
    import httpx

    port = _free_port()
    db_path = TMP / "server.db"
    env = {**os.environ, "DATABASE_URL": f"sqlite:///{db_path.as_posix()}", "SEED_DEMO": "true",
           # An empty reference cache forces a full baseline fit (300 GPU simulations) plus
           # scoring while the uploads run: the heaviest FlyBrain work the server does.
           "FLYBRAIN_REFERENCE_CACHE_DIR": str(TMP / "ref_cache")}
    log = (TMP / "server.log").open("w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1",
                            "--port", str(port)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            try:
                if httpx.get(base + "/", timeout=2).status_code < 500:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        node = httpx.Client(base_url=base, timeout=30, headers={"X-Node-Key": "demo-node-key-123"})
        times, codes = [], []
        t0 = time.time()
        scored_at = None
        while time.time() - t0 < 600:
            s = time.perf_counter()
            r = node.post("/node/sensors", json={"temperature": 28.5, "humidity": 76.0, "soil_moisture": 71.0})
            times.append((time.perf_counter() - s) * 1000)
            codes.append(r.status_code)
            if len(times) % 8 == 0:
                c = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
                n = c.execute("select count(*) from anomaly_scores").fetchone()[0]
                c.close()
                if n:
                    scored_at = time.time() - t0
                    break
            time.sleep(0.25)
    finally:
        # The whole tree: uvicorn and its FlyBrain worker process.
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(srv.pid)], capture_output=True)
        srv.wait(timeout=30)
        log.close()
    srt = sorted(times)
    p95 = srt[min(len(srt) - 1, int(0.95 * len(srt)))]
    server_log = (TMP / "server.log").read_text(encoding="utf-8", errors="replace")
    fb_lines = [ln for ln in server_log.splitlines() if "FlyBrain" in ln or "flybrain" in ln]
    result = {"uploads": len(times), "all_200": all(c == 200 for c in codes),
              "p50_ms": round(statistics.median(srt), 1), "p95_ms": round(p95, 1), "max_ms": round(srt[-1], 1),
              "seconds_until_first_score": None if scored_at is None else round(scored_at, 1),
              "flybrain_log": fb_lines[-6:]}
    _record("upload_latency_while_scoring", result)
    print(json.dumps(result, indent=1))
    assert scored_at is not None, "FlyBrain never stored a score during the test"
    assert result["all_200"]
    assert p95 < 150
