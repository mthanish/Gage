"""Part 2 for ERA5-Land: convert, clean and profile the three Karnataka sites.

    python scripts/flybrain/part2_era5.py
Needs data/public/era5_land/era5_land_karnataka.csv (the combined, already converted
file) or per-site downloads data/public/era5_land/<site>.<zip|csv>
(scripts/flybrain/era5_download.py).
Writes data/public/clean/era5_<site>.csv and test_runs/flybrain/part2_era5.json.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fbdata  # noqa: E402


def main():
    out = {}
    (fbdata.PUB / "clean").mkdir(parents=True, exist_ok=True)
    for name, loader in fbdata.era5_available().items():
        site = name.removeprefix("era5_")
        per_site = fbdata._per_site_file(site)
        src = per_site or fbdata.ERA5_COMBINED
        raw = fbdata.era5_raw(site) if per_site else fbdata.era5_combined(site)
        df, counts = loader()
        dt = raw.t.diff().dt.total_seconds()
        sp = fbdata.split(df)
        out[name] = {
            "file": src.name, "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "raw": {"rows": len(raw), "columns": list(raw.columns), "time_min": str(raw.t.min()),
                    "time_max": str(raw.t.max()), "median_interval_seconds": float(dt.median()),
                    "gaps_over_1h": int((dt > 3600).sum())},
            "cleaning": counts,
            "clean": {"rows": len(df), "describe": df[list(fbdata.CHANNELS)].describe().round(3).to_dict()},
            "splits": {k: {"rows": len(v), "from": str(v.t.min()), "to": str(v.t.max())} for k, v in sp.items()},
        }
        df.to_csv(fbdata.PUB / "clean" / f"{name}.csv", index=False)
    if not out:
        raise SystemExit("no ERA5-Land files in data/public/era5_land: run scripts/flybrain/era5_download.py")
    p = fbdata.ROOT / "test_runs/flybrain/part2_era5.json"
    p.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: {"clean": v["clean"]["rows"], "cleaning": v["cleaning"]} for k, v in out.items()},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
