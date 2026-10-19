"""Live check of POST /api/flybrain/simulate and GET /api/flybrain/demo.

    python scripts/flybrain/sim_endpoint_check.py
Starts the server on a COPY of storage/observations.db (FlyBrain on the real graph, as in .env),
signs in as the demo farmer, calls both endpoints, checks that no alert row was written, and
stops the whole server process tree. Writes test_runs/flybrain/sim_endpoint_check.json.
"""
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = [  # (place, start, end, why)
    ("Mandya", "2024-04-24", "2024-04-30", "April 2024 heat wave, Mandya's hottest afternoons (38.7 C)"),
    ("Mudhol", "2024-04-24", "2024-04-30", "same week at Mudhol, above Gage's 40 C line (41.6 C on 30 April)"),
    ("Mandya", "2017-08-22", "2017-08-28", "Mandya's wettest soil (43 %), August 2017 monsoon"),
    ("Mandya", "2019-02-21", "2019-02-27", "Mandya's driest air (7.5 % humidity, 25 February 2019)"),
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="gage_sim_check_"))
    db = tmp / "observations.db"
    shutil.copy(ROOT / "storage/observations.db", db)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "DATABASE_URL": f"sqlite:///{db.as_posix()}", "LLM_PROVIDER": "mock"}
    log = (tmp / "server.log").open("w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1",
                            "--port", str(port)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    out = {"windows": []}
    try:
        for _ in range(240):
            try:
                if httpx.get(base + "/", timeout=2).status_code < 500:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        alerts_before = sqlite3.connect(db).execute("select count(*) from alerts").fetchone()[0]
        tok = httpx.post(base + "/auth/login", json={"phone": "9999999999", "password": "demo1234"}).json()
        c = httpx.Client(base_url=base, timeout=600, headers={"Authorization": f"Bearer {tok['access_token']}"})
        out["no_token"] = httpx.get(base + "/api/flybrain/demo").status_code
        out["bad_range"] = c.post("/api/flybrain/simulate", json={"start_date": "2024-04-30",
                                                                  "end_date": "2024-04-24"}).json()
        for place, start, end, why in WINDOWS:
            t = time.time()
            r = c.post("/api/flybrain/simulate", json={"start_date": start, "end_date": end, "place": place})
            body = r.json()
            body.update(http=r.status_code, seconds=round(time.time() - t, 1), why=why)
            out["windows"].append(body)
            print(place, start, end, r.status_code, body.get("max_score"), body.get("threshold"),
                  body.get("anomalous_days"), flush=True)
        t = time.time()
        r = c.get("/api/flybrain/demo")
        out["demo"] = {**r.json(), "http": r.status_code, "seconds": round(time.time() - t, 1)}
        print("demo", r.status_code, out["demo"].get("place"), out["demo"].get("start_date"),
              out["demo"].get("max_score"), out["demo"].get("anomalous_days"), flush=True)
        out["alerts_written"] = sqlite3.connect(db).execute("select count(*) from alerts").fetchone()[0] - alerts_before
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(srv.pid)], capture_output=True)
        srv.wait(timeout=30)
        log.close()
    (ROOT / "test_runs/flybrain/sim_endpoint_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
