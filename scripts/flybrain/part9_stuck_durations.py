"""Part 9: how long normal readings stay unchanged, per channel, in hours; choose the
stuck-sensor window per channel.

    python scripts/flybrain/part9_stuck_durations.py
A run is a stretch of exactly equal values of one channel with no reporting gap over
MAX_GAP_MINUTES (a longer gap breaks it). At each reading, "unchanged for" = time since
the run started. The rule flags a reading when that reaches the channel's window.

Normal data: radish (same ESP32 + DHT22 + capacitive hardware; clean file) and Gage's own
stored node readings (storage/observations.db, read-only; all bench-test data), cleaned like
the live FlyBrain service: soil-0 runs of 3 or more and all-zero rows left out (a
disconnected probe is a fault, reported separately). For each channel the chosen window is
the smallest of CANDIDATE_HOURS that flags under TARGET of the readings on BOTH. Flag rates
at the chosen windows are also reported for jute, grapevine and the ERA5-Land places.
Writes test_runs/flybrain/part9_stuck_durations.json.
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

MAX_GAP_MINUTES = 60
CANDIDATE_HOURS = (0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72)
TARGET = 0.02
CH = ("temperature", "humidity", "soil_moisture")


def unchanged_hours(t: pd.Series, v: pd.Series) -> np.ndarray:
    """Hours each reading's value has been unchanged (0 for a missing value or after a gap)."""
    ts = t.to_numpy(dtype="datetime64[s]").astype(np.int64)
    vals = v.to_numpy(dtype=object)
    out = np.zeros(len(vals))
    start = None
    for i, x in enumerate(vals):
        missing = x is None or (isinstance(x, float) and np.isnan(x))
        gap = i > 0 and ts[i] - ts[i - 1] > MAX_GAP_MINUTES * 60
        if missing:
            start = None
            continue
        if start is None or gap or x != vals[i - 1]:
            start = ts[i]
        out[i] = (ts[i] - start) / 3600
    return out


def profile(df: pd.DataFrame, channels) -> dict:
    out = {}
    for ch in channels:
        h = unchanged_hours(df.t, df[ch])
        # run lengths in hours: the value at the last reading of each run
        ends = np.append(h[1:] <= h[:-1], True) if len(h) else np.zeros(0, bool)
        runs = h[ends]
        out[ch] = {"readings": len(h),
                   "run_hours_p50_p90_p99_max": [round(float(np.percentile(runs, q)), 2) for q in (50, 90, 99)]
                   + [round(float(runs.max()), 2)],
                   "flag_share_by_window_hours": {str(w): round(float((h >= w).mean()), 5)
                                                  for w in CANDIDATE_HOURS}}
    return out


def node_data() -> tuple[pd.DataFrame, dict]:
    c = sqlite3.connect(f"file:{(ROOT / 'storage/observations.db').as_posix()}?mode=ro", uri=True)
    df = pd.read_sql_query("select node_id, timestamp as t, temperature, humidity, soil_moisture "
                           "from sensor_readings order by node_id, timestamp, id", c, parse_dates=["t"])
    c.close()
    # the live FlyBrain cleaning: soil exactly 0 for 3+ readings, or every channel 0 = disconnected
    bad = np.zeros(len(df), bool)
    z = (df.soil_moisture == 0).to_numpy()
    i = 0
    while i < len(z):
        j = i
        while j < len(z) and z[j]:
            j += 1
        if j - i >= 3:
            bad[i:j] = True
        i = max(j, i + 1)
    bad |= ((df.temperature == 0) & (df.humidity == 0) & (df.soil_moisture == 0)).to_numpy()
    info = {"rows": len(df), "nodes": int(df.node_id.nunique()), "left_out_disconnected": int(bad.sum()),
            "from": str(df.t.min()), "to": str(df.t.max()),
            "median_interval_seconds": float(df.t.diff().dt.total_seconds().median()),
            "note": "all bench-test readings; the node has never been in a field"}
    return df[~bad].reset_index(drop=True), info, df[bad].reset_index(drop=True)


def main():
    radish = pd.read_csv(fbdata.PUB / "clean/radish.csv", parse_dates=["t"])
    node, node_info, node_bad = node_data()
    res = {"max_gap_minutes": MAX_GAP_MINUTES, "target_flag_share": TARGET,
           "radish": {"rows": len(radish), "profile": profile(radish, CH)},
           "gage_node": {**node_info, "profile": profile(node, CH)}}
    chosen = {}
    for ch in CH:
        for w in CANDIDATE_HOURS:
            r = res["radish"]["profile"][ch]["flag_share_by_window_hours"][str(w)]
            g = res["gage_node"]["profile"][ch]["flag_share_by_window_hours"][str(w)]
            if r < TARGET and g < TARGET:
                chosen[ch] = w
                break
    res["chosen_window_hours"] = chosen
    res["flag_share_at_chosen"] = {}
    others = {"radish": radish, "gage_node": node}
    for name in ("jute", "grapevine", *[f"era5_{s}" for s in fbdata.ERA5_SITES]):
        p = fbdata.PUB / "clean" / f"{name}.csv"
        if p.is_file():
            others[name] = pd.read_csv(p, parse_dates=["t"])
    for name, df in others.items():
        res["flag_share_at_chosen"][name] = {
            ch: round(float((unchanged_hours(df.t, df[ch]) >= chosen[ch]).mean()), 5)
            for ch in CH if ch in chosen and df[ch].notna().any()}
    # the disconnected-probe readings left out above: would the rule catch them?
    if len(node_bad):
        h = unchanged_hours(node_bad.t, node_bad.soil_moisture)
        res["gage_node_disconnected_soil_zero"] = {
            "readings": len(node_bad), "longest_unchanged_hours": round(float(h.max()), 2),
            "flagged_at_chosen_soil_window": round(float((h >= chosen["soil_moisture"]).mean()), 4)}
    out = ROOT / "test_runs/flybrain/part9_stuck_durations.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("chosen_window_hours", "flag_share_at_chosen")}, indent=1))
    for name in ("radish", "gage_node"):
        for ch in CH:
            print(name, ch, res[name]["profile"][ch]["run_hours_p50_p90_p99_max"],
                  res[name]["profile"][ch]["flag_share_by_window_hours"])


if __name__ == "__main__":
    main()
