"""How a real Gage node's readings score against each reference baseline.

    python scripts/flybrain/part8_reference_check.py
Reads farm 1's readings with a connected soil probe (READ-ONLY). Every one of
them is bench-test data (before 2026-10-01; the 85 later readings all have soil
moisture 0, a disconnected probe). They are used ONLY to see where a real ESP32 +
DHT22 + capacitive probe's values fall on each reference's scale: never to choose
settings or fit a baseline. Scores them on the real graph (mapping B, live
settings) against the Karnataka ERA5-Land and the radish reference baselines.
Writes test_runs/flybrain/part8_reference_check.json.
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.ai import flybrain_live  # noqa: E402
from backend.config import get_settings  # noqa: E402

CH = ("temperature", "humidity", "soil_moisture")


def main():
    s = get_settings()
    spec = ("malecns", s.flybrain_raw_dir, s.flybrain_compiled_dir, s.flybrain_mapping,
            float(s.flybrain_rate_scale), int(s.flybrain_sim_steps), s.flybrain_readout, s.flybrain_score)
    c = sqlite3.connect(f"file:{(ROOT / 'storage/observations.db').as_posix()}?mode=ro", uri=True)
    rows = c.execute("select temperature, humidity, soil_moisture from sensor_readings where farm_id=1 and "
                     "temperature is not null and humidity is not null and soil_moisture is not null and "
                     "soil_moisture != 0 order by timestamp").fetchall()
    c.close()
    readings = [dict(zip(CH, r)) for r in rows]
    out = {"readings": len(readings),
           "farm_values": {ch: [float(min(r[ch] for r in readings)), float(np.median([r[ch] for r in readings])),
                                float(max(r[ch] for r in readings))] for ch in CH}, "references": {}}
    refs = {"karnataka_era5": [p.strip() for p in s.flybrain_reference_era5_csvs.split(",")],
            "radish": [s.flybrain_reference_csv]}
    for name, paths in refs.items():
        ref = flybrain_live.reference(spec, name, paths, s.flybrain_reference_cache_dir,
                                      s.flybrain_live_baseline_size, s.flybrain_live_validation_size)
        thr = float(np.percentile(ref["val_scores"], 99))
        nz = [{ch: (r[ch] - ref["mins"][ch]) / (ref["maxs"][ch] - ref["mins"][ch]) for ch in CH} for r in readings]
        sc = flybrain_live._scores(spec, flybrain_live._rates(spec, nz), ref["mean"], ref["std"])
        out["references"][name] = {
            "reference_range": {ch: [ref["mins"][ch], ref["maxs"][ch]] for ch in CH},
            "threshold_p99": round(thr, 4), "flagged": int((sc > thr).sum()),
            "share_flagged": round(float((sc > thr).mean()), 4),
            "score_min_median_max": [round(float(sc.min()), 4), round(float(np.median(sc)), 4),
                                     round(float(sc.max()), 4)],
            "normalised_soil_min_max": [round(min(r["soil_moisture"] for r in nz), 3),
                                        round(max(r["soil_moisture"] for r in nz), 3)]}
        print(name, out["references"][name], flush=True)
    (ROOT / "test_runs/flybrain/part8_reference_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
