"""Score every day of the ERA5-Land data on the live FlyBrain pipeline, for GET /api/flybrain/demo.

    python scripts/flybrain/era5_daily_scan.py                # Mandya
    python scripts/flybrain/era5_daily_scan.py Belagavi Mudhol
One reading per day (09:00 UTC, 14:30 IST), real MaleCNS graph, mapping B, Karnataka reference
baseline: services/flybrain_sim.scan. About 0.36 s a day on the RTX 3050 (4,018 days a place).
Writes data/flybrain_reference/era5_daily_scores_<place>.json (gitignored) and a summary to
test_runs/flybrain/era5_daily_scan_<place>.json.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def main(places: list[str]):
    import numpy as np

    from backend.services import anomaly, flybrain_sim

    try:
        for place in places:
            t = time.time()
            out = flybrain_sim.scan(place)
            sc = np.array([s for _, s in out["days"]])
            top = sorted(out["days"], key=lambda d: -d[1])[:10]
            summary = {"place": place, "days": len(sc), "seconds": round(time.time() - t, 1),
                       "threshold": round(out["threshold"], 4),
                       "days_above_threshold": int((sc > out["threshold"]).sum()),
                       "days_above_0_7": int((sc > 0.7).sum()),
                       "score_min_median_max": [round(float(sc.min()), 4), round(float(np.median(sc)), 4),
                                                round(float(sc.max()), 4)],
                       "top_10_days": top}
            (ROOT / f"test_runs/flybrain/era5_daily_scan_{place.lower()}.json").write_text(
                json.dumps(summary, indent=1), encoding="utf-8")
            print(json.dumps({k: v for k, v in summary.items() if k != "top_10_days"}), flush=True)
    finally:
        anomaly.shutdown()


if __name__ == "__main__":
    main(sys.argv[1:] or ["Mandya"])
