"""Part 8: how the stuck-sensor rule (12 identical readings in a row) behaves on real data.

    python scripts/flybrain/part8_stuck_rule.py
Uses the rule from backend/services/stuck_sensor.py unchanged. For every cleaned public
dataset and for Gage's own stored node readings (storage/observations.db, read-only):
  false flags: share of readings at which the rule would be flagging, per channel, on
    data with no known faults; plus how many separate flagged runs and the longest
  detection: 60 simulated stuck faults per dataset on the test slice (one channel held
    at its starting value for one event window, the same window as Part 5); whether
    the rule flags it by the end, and after how many readings and how much time
Writes test_runs/flybrain/part8_stuck_rule.json.
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fbdata  # noqa: E402
from backend.services.stuck_sensor import trailing_run  # noqa: E402

# The rule this analysis measured (12 readings in a row). Replaced by per-channel
# time windows after it flagged 51-66 % of soil readings: part9_stuck_durations.py.
STUCK_RUN = 12

N_FAULTS = 60
SEED = 8


def run_lengths(values: np.ndarray) -> np.ndarray:
    """For each position, the length of the run of identical values ending there
    (0 for a missing value): the same quantity trailing_run reports for the latest one."""
    out = np.zeros(len(values), int)
    prev, n = None, 0
    for i, v in enumerate(values):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            prev, n = None, 0
        elif prev is not None and v == prev:
            n += 1
        else:
            prev, n = v, 1
        out[i] = n
    return out


def false_flags(df: pd.DataFrame, channels) -> dict:
    out = {}
    for ch in channels:
        rl = run_lengths(df[ch].to_numpy(dtype=object))
        flagged = rl >= STUCK_RUN
        ends = (rl >= STUCK_RUN) & np.append(rl[1:] <= rl[:-1], True)  # last position of each run
        out[ch] = {"readings": len(df), "flagged_share": round(float(flagged.mean()), 5),
                   "flagged_runs": int(ends.sum()), "longest_run": int(rl.max()) if len(rl) else 0,
                   "distinct_values": int(df[ch].nunique())}
    return out


def detection(test: pd.DataFrame, channels, window: int, interval_s: float) -> dict:
    rng = np.random.default_rng(SEED)
    hits, delays = 0, []
    for _ in range(N_FAULTS):
        ch = channels[int(rng.integers(len(channels)))]
        start = int(rng.integers(0, len(test) - window))
        values = list(test[ch].to_numpy(dtype=object)[: start + window])
        values[start:start + window] = [values[start]] * window
        # the rule as deployed: does the latest reading show a run of >= STUCK_RUN?
        _, n = trailing_run(values)
        hits += n >= STUCK_RUN
        # first reading of the fault at which the rule flags (a run can start earlier
        # if the readings before the fault already had the same value)
        rl = run_lengths(np.array(values, dtype=object))
        first = next((i - start + 1 for i in range(start, start + window) if rl[i] >= STUCK_RUN), None)
        if first is not None:
            delays.append(first)
    return {"faults": N_FAULTS, "fault_length_readings": window, "flagged_by_the_end": hits,
            "detection_rate": round(hits / N_FAULTS, 3),
            "readings_until_flagged_median": float(np.median(delays)) if delays else None,
            "time_until_flagged_median_hours": (round(float(np.median(delays)) * interval_s / 3600, 2)
                                                if delays else None)}


def main():
    out = {"rule": f"same value {STUCK_RUN} readings in a row", "datasets": {}}
    sets = {"radish": "radish", "jute": "jute", "grapevine": "grapevine",
            **{f"era5_{s}": f"era5_{s}" for s in fbdata.ERA5_SITES}}
    for name, file in sets.items():
        path = fbdata.PUB / "clean" / f"{file}.csv"
        if not path.is_file():
            out["datasets"][name] = {"skipped": f"{path.name} not found"}
            continue
        df = pd.read_csv(path, parse_dates=["t"])
        channels = fbdata.channels_of(df)
        normal = df[df.event == 0].reset_index(drop=True)
        interval = float(df.t.diff().dt.total_seconds().median())
        window = fbdata.EVENT_WINDOW[name]
        test = fbdata.split(normal)["test"]
        out["datasets"][name] = {
            "median_interval_seconds": interval, "channels": list(channels),
            "false_flags_on_normal_data": false_flags(normal, channels),
            "simulated_stuck_faults": detection(test, list(channels), window, interval),
        }

    db = ROOT / "storage" / "observations.db"
    if db.is_file():
        c = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        rows = pd.read_sql_query("select node_id, timestamp, temperature, humidity, soil_moisture "
                                 "from sensor_readings order by node_id, timestamp, id", c)
        c.close()
        per_node = {}
        for node, g in rows.groupby("node_id"):
            g = g.reset_index(drop=True)
            per_node[str(node)] = {
                "readings": len(g), "from": str(g.timestamp.min()), "to": str(g.timestamp.max()),
                "per_channel": false_flags(g, fbdata.CHANNELS),
                "flagged_now": {ch: trailing_run(list(g[ch].where(g[ch].notna(), None)))[1] >= STUCK_RUN
                                for ch in fbdata.CHANNELS},
            }
        out["gage_node_readings"] = {"note": "bench-test readings before 2026-10-01; never a real field",
                                     "nodes": per_node}
    p = ROOT / "test_runs/flybrain/part8_stuck_rule.json"
    p.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
