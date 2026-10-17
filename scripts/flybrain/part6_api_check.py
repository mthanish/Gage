"""Part 6: what the API shows for FlyBrain on the real graph (throwaway database).

    FLYBRAIN_REFERENCE=radish python scripts/flybrain/part6_api_check.py
Starts the server on a temp database with the demo farm, uploads one sensor
reading, waits for FlyBrain to store a score, logs in as the demo farmer and
saves GET /farm/1/anomaly to test_runs/flybrain/part6_api_check.json.
"""
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="gage_api_check_"))
    db = tmp / "api.db"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "DATABASE_URL": f"sqlite:///{db.as_posix()}", "SEED_DEMO": "true",
           "LLM_PROVIDER": "mock", "FLYBRAIN_GRAPH": "malecns"}
    log = (tmp / "server.log").open("w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1",
                            "--port", str(port)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            try:
                if httpx.get(base + "/", timeout=2).status_code < 500:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        page = httpx.get(base + "/", timeout=10)
        node = httpx.Client(base_url=base, timeout=30, headers={"X-Node-Key": "demo-node-key-123"})
        up = node.post("/node/sensors", json={"temperature": 28.5, "humidity": 76.0, "soil_moisture": 71.0})
        for _ in range(600):
            c = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
            n = c.execute("select count(*) from anomaly_scores").fetchone()[0]
            c.close()
            if n:
                break
            time.sleep(1)
        tok = httpx.post(base + "/auth/login", json={"phone": "9999999999", "password": "demo1234"}).json()
        status = httpx.get(base + "/farm/1/anomaly",
                           headers={"Authorization": f"Bearer {tok['access_token']}"}).json()
    finally:
        # The whole tree: uvicorn and its FlyBrain worker process.
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(srv.pid)], capture_output=True)
        srv.wait(timeout=30)
        log.close()
    out = {"dashboard_page_status": page.status_code, "upload_status": up.status_code,
           "scores_stored": n, "flybrain_reference": os.environ.get("FLYBRAIN_REFERENCE", "(default)"),
           "anomaly_endpoint": status}
    # Optional first argument: output file name (default keeps the Part 6 evidence path).
    name = sys.argv[1] if len(sys.argv) > 1 else "part6_api_check.json"
    (ROOT / "test_runs/flybrain" / name).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
