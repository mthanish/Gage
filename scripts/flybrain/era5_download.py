"""Download ERA5-Land hourly time series for three Karnataka sugarcane areas.

    python scripts/flybrain/era5_download.py
Copernicus Climate Data Store dataset reanalysis-era5-land-timeseries
(doi 10.24381/ee82e357, CC-BY). Credentials come from ~/.cdsapirc (or the
CDSAPI_URL / CDSAPI_KEY environment variables), read by cdsapi itself; this
script never reads or prints them. The dataset licence must be accepted once on
the CDS website. Files go to data/public/era5_land/<site>.<zip|csv>; a site whose
file already exists is skipped. Writes test_runs/flybrain/era5_download.json.
"""
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/public/era5_land"
SITES = {"mandya": (12.52, 76.90), "belagavi": (15.85, 74.50), "mudhol": (16.33, 75.28)}
DATASET = "reanalysis-era5-land-timeseries"
VARIABLES = ["2m_temperature", "2m_dewpoint_temperature", "volumetric_soil_water_layer_1"]
DATES = "2015-01-01/2025-12-31"


def main():
    import cdsapi

    OUT.mkdir(parents=True, exist_ok=True)
    report = {"dataset": DATASET, "variables": VARIABLES, "date": DATES, "sites": {}}
    client = cdsapi.Client(quiet=True)
    for site, (lat, lon) in SITES.items():
        done = sorted(OUT.glob(f"{site}.*"))
        if done:
            report["sites"][site] = {"file": done[0].name, "skipped": "already downloaded"}
            continue
        target = OUT / f"{site}.download"
        t0 = time.time()
        try:
            client.retrieve(DATASET, {"variable": VARIABLES, "location": {"latitude": lat, "longitude": lon},
                                      "date": [DATES], "data_format": "csv"}).download(str(target))
        except Exception as exc:     # the message never contains the key
            report["sites"][site] = {"error": f"{type(exc).__name__}: {exc}"}
            print(site, "FAILED:", type(exc).__name__, exc, flush=True)
            continue
        final = target.with_suffix(".zip" if zipfile.is_zipfile(target) else ".csv")
        target.rename(final)
        report["sites"][site] = {"file": final.name, "bytes": final.stat().st_size,
                                 "seconds": round(time.time() - t0, 1), "lat": lat, "lon": lon}
        print(site, report["sites"][site], flush=True)
    (ROOT / "test_runs/flybrain/era5_download.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if all("error" not in v for v in report["sites"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
