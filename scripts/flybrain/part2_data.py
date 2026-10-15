"""Part 2: profile and clean the public datasets; write the numbers for the data cards.

    python scripts/flybrain/part2_data.py
Writes test_runs/flybrain/part2_data.json and data/public/clean/<name>.csv.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fbdata  # noqa: E402

FILES = {
    "radish": ["radish/Raw Dataset of Radish Microgreens.csv", "radish/Radish Microgreens Training Dataset.csv"],
    "jute": ["jute/Summer Jute Environmental Sensor Dataset from Bangladesh.csv"],
    "grapevine": ["grapevine/environmental_data.zip"],
}


def profile_raw(name):
    if name == "grapevine":
        files = sorted((fbdata.PUB / "grapevine/environmental_data/env_data").glob("*_original_*"))
        raw = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
        t = pd.to_datetime(raw.date, format="%m/%d/%Y")
    elif name == "radish":
        raw = pd.read_csv(fbdata.PUB / FILES[name][0])
        t = pd.to_datetime(raw.received_at.str[:23])
    else:
        raw = pd.read_csv(fbdata.PUB / FILES[name][0])
        t = pd.to_datetime(raw.DateTime)
    dt = t.sort_values().diff().dt.total_seconds()
    return {"rows": len(raw), "columns": [str(c) for c in raw.columns], "time_min": str(t.min()),
            "time_max": str(t.max()), "median_interval_seconds": float(dt.median()),
            "gaps_over_1h": int((dt > 3600).sum()), "missing_values": {str(k): int(v) for k, v in
                                                                      raw.isna().sum().items() if v}}


def main():
    out = {}
    (fbdata.PUB / "clean").mkdir(exist_ok=True)
    for name, loader in fbdata.LOADERS.items():
        df, counts = loader()
        chans = fbdata.channels_of(df)
        sp = fbdata.split(df)
        dt = df.t.diff().dt.total_seconds()
        out[name] = {
            "files_sha256": {f: hashlib.sha256((fbdata.PUB / f).read_bytes()).hexdigest() for f in FILES[name]},
            "raw": profile_raw(name), "cleaning": counts, "channels_used": list(chans),
            "clean": {"rows": len(df), "time_min": str(df.t.min()), "time_max": str(df.t.max()),
                      "median_interval_seconds": float(dt.median()),
                      "describe": df[list(chans)].describe().round(3).to_dict()},
            "splits": {k: {"rows": len(v), "from": str(v.t.min()), "to": str(v.t.max()),
                           "event_rows": int(v.event.sum())} for k, v in sp.items()},
        }
        df.to_csv(fbdata.PUB / "clean" / f"{name}.csv", index=False)
    p = fbdata.ROOT / "test_runs/flybrain/part2_data.json"
    p.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: {"clean": v["clean"]["rows"], "cleaning": v["cleaning"], "splits": v["splits"]}
                      for k, v in out.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
