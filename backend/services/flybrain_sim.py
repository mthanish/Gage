"""FlyBrain weather simulation: run past ERA5-Land weather through the live FlyBrain pipeline.

For a date range at one place (Mandya, Belagavi or Mudhol), one real hourly ERA5-Land
reading per day is taken: 09:00 UTC (14:30 IST), near the daily temperature peak, so heat
spikes are not averaged away. Each reading is scored exactly as live FlyBrain scores a
farm reading: the real MaleCNS graph, mapping B, the live settings, the Karnataka ERA5-Land
reference baseline, normalised to that baseline's range, in the FlyBrain worker process.

Threshold: Gage's calibrated one, the 99th percentile of the reference baseline's
validation scores (services/anomaly.py). NOT 0.7: 0.7 is the minimum test AUROC FlyBrain had
to reach before Gage may raise its alerts at all (FLYBRAIN_ALERT_MIN_AUROC), not a score.

A simulated alert is returned, never stored: no Alert row is written. ERA5-Land is model
reanalysis on a ~9 km grid, not a field sensor; scores before July 2020 fall inside the
reference's own baseline slice.
"""
import csv
import logging
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from backend.config import get_settings

logger = logging.getLogger("gage.flybrain.sim")

PLACES = ("Mandya", "Belagavi", "Mudhol")
DAILY_HOUR_UTC = 9            # 14:30 IST
MAX_DAYS = 31
WINDOW_DAYS = 7
CHANNELS = ("temperature", "humidity", "soil_moisture")
_lock = threading.Lock()
_data: dict[str, list[dict]] | None = None
_ref: dict | None = None


class SimulationError(ValueError):
    """Bad input (unknown place, dates outside the data, too long a range)."""


class SimulationUnavailable(RuntimeError):
    """The ERA5 file, the real graph or the daily scan is not available."""


def _load() -> dict[str, list[dict]]:
    """Per place, the 09:00 UTC reading of every day, oldest first (read once)."""
    global _data
    with _lock:
        if _data is None:
            path = Path(get_settings().flybrain_era5_csv)
            if not path.is_file():
                raise SimulationUnavailable(f"ERA5-Land file not found: {path}")
            out: dict[str, list[dict]] = {p: [] for p in PLACES}
            with path.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    t = datetime.fromisoformat(r["timestamp_utc"])
                    if t.hour == DAILY_HOUR_UTC and r["place"] in out:
                        out[r["place"]].append({"date": t.date(), "temperature": float(r["temperature_c"]),
                                                "humidity": float(r["humidity_pct"]),
                                                "soil_moisture": float(r["soil_moisture_pct"])})
            for rows in out.values():
                rows.sort(key=lambda x: x["date"])
            _data = out
    return _data


def _spec() -> tuple:
    """The live real-graph spec, always with mapping B (the validation winner)."""
    s = get_settings()
    return ("malecns", s.flybrain_raw_dir, s.flybrain_compiled_dir, "B", float(s.flybrain_rate_scale),
            int(s.flybrain_sim_steps), s.flybrain_readout, s.flybrain_score)


def _reference() -> dict:
    """The Karnataka ERA5-Land reference baseline (fitted once, cached on disk by the worker)."""
    global _ref
    if _ref is None:
        from backend.services import anomaly

        s = get_settings()
        paths = [p.strip() for p in s.flybrain_reference_era5_csvs.split(",")]
        try:
            fitted = anomaly._in_worker("reference_live", _spec(), "karnataka_era5", paths,
                                        s.flybrain_reference_cache_dir, s.flybrain_live_baseline_size,
                                        s.flybrain_live_validation_size)
        except Exception as exc:
            raise SimulationUnavailable(f"FlyBrain reference baseline unavailable: {type(exc).__name__}: {exc}")
        _ref = {**fitted, "threshold": float(np.percentile(fitted["val_scores"], s.flybrain_threshold_percentile)),
                "percentile": s.flybrain_threshold_percentile}
    return _ref


def _baseline_stats(place: str) -> dict:
    """Mean and SD of each channel over this place's reference baseline slice (first 50 % of
    its days), to say which channel departs most from normal."""
    rows = _load()[place]
    base = rows[:len(rows) // 2]
    return {ch: (float(np.mean([r[ch] for r in base])), float(np.std([r[ch] for r in base])) or 1.0)
            for ch in CHANNELS}


def _rows(place: str, start: date, end: date) -> list[dict]:
    if place not in PLACES:
        raise SimulationError(f"unknown place {place!r}: use one of {', '.join(PLACES)}")
    if end < start:
        raise SimulationError("end_date is before start_date")
    if (end - start).days + 1 > MAX_DAYS:
        raise SimulationError(f"at most {MAX_DAYS} days per simulation")
    rows = _load()[place]
    first, last = rows[0]["date"], rows[-1]["date"]
    if start < first or end > last:
        raise SimulationError(f"ERA5-Land data covers {first} to {last}")
    return [r for r in rows if start <= r["date"] <= end]


def _describe(day: dict, place: str) -> tuple[str, str]:
    """(what is unusual, the risk sentence) from the channel furthest from this place's normal."""
    s = get_settings()
    stats = _baseline_stats(place)
    z = {ch: (day[ch] - m) / sd for ch, (m, sd) in stats.items()}
    ch = max(z, key=lambda c: abs(z[c]))
    high = z[ch] > 0
    what = {("temperature", True): "high temperature anomaly", ("temperature", False): "low temperature anomaly",
            ("humidity", True): "high humidity anomaly", ("humidity", False): "low humidity anomaly",
            ("soil_moisture", True): "high soil moisture anomaly (heavy rain or waterlogging)",
            ("soil_moisture", False): "low soil moisture anomaly"}[(ch, high)]
    if day["temperature"] > s.temperature_max:
        risk = (f"Air temperature {day['temperature']:g} C is above Gage's {s.temperature_max:g} C "
                "heat-stress line: risk of heat stress to the sugarcane crop.")
    elif ch == "temperature" and high:
        risk = (f"Unusually hot for {place} ({day['temperature']:g} C at 14:30 IST), though below Gage's "
                f"{s.temperature_max:g} C heat-stress line: watch for heat stress to the sugarcane crop.")
    elif ch == "humidity" and not high:
        risk = f"Very dry air ({day['humidity']:g} % humidity): watch irrigation and crop water stress."
    elif ch == "humidity" and high and day["humidity"] > s.humidity_max:
        risk = (f"Humidity {day['humidity']:g} % is above Gage's {s.humidity_max:g} % line: "
                "disease risk for the sugarcane crop.")
    elif ch == "soil_moisture" and high:
        risk = "Waterlogging risk: check field drainage."
    else:
        risk = "Conditions unusual for this place; check the field."
    return what, risk


def simulate(place: str, start: date, end: date) -> dict:
    """Score one ERA5-Land reading per day in [start, end] at `place` on the live FlyBrain
    pipeline; a simulated alert if any day is above Gage's calibrated threshold."""
    from backend.services import anomaly

    rows = _rows(place, start, end)
    ref = _reference()
    readings = [{ch: (r[ch] - ref["mins"][ch]) / (ref["maxs"][ch] - ref["mins"][ch]) for ch in CHANNELS}
                for r in rows]
    try:
        scores = anomaly._in_worker("score_many_live", _spec(), ref["mean"], ref["std"], readings)
    except Exception as exc:
        raise SimulationUnavailable(f"FlyBrain could not score: {type(exc).__name__}: {exc}")
    thr = ref["threshold"]
    days = [{"date": str(r["date"]), "temperature_c": r["temperature"], "humidity_pct": r["humidity"],
             "soil_moisture_pct": r["soil_moisture"], "score": round(float(sc), 4),
             "above_threshold": bool(sc > thr), "above_0_7": bool(sc > 0.7)} for r, sc in zip(rows, scores)]
    worst = max(range(len(days)), key=lambda i: days[i]["score"])
    flagged = [d["date"] for d in days if d["above_threshold"]]
    alert = {"fired": bool(flagged), "simulated": True, "stored": False, "message": None}
    if flagged:
        what, risk = _describe(rows[worst], place)
        alert["message"] = (f"FlyBrain detected unusual field conditions: {what} on {days[worst]['date']} "
                            f"at {place}. {risk}")
        if len(flagged) > 1:
            alert["message"] += f" ({len(flagged)} of {len(days)} days above the threshold.)"
    logger.info("flybrain simulation %s %s..%s: max %.3f on %s, threshold %.3f, %d day(s) flagged",
                place, start, end, days[worst]["score"], days[worst]["date"], thr, len(flagged))
    return {
        "place": place, "start_date": str(start), "end_date": str(end),
        "max_score": days[worst]["score"], "max_score_date": days[worst]["date"],
        "threshold": round(thr, 4),
        "threshold_rule": (f"Gage's calibrated FlyBrain threshold: the {ref['percentile']:g}th percentile of "
                           "the Karnataka reference baseline's validation scores"),
        "about_0_7": ("0.7 is not a score threshold: it is the minimum test AUROC FlyBrain had to reach "
                      "(it reached 0.8328) before Gage may raise its alerts. Scores are shown against it "
                      "only for comparison (above_0_7)."),
        "anomalous_days": flagged, "alert": alert, "days": days,
        "graph": "real MaleCNS v1.0 connections, mapping B (thermo- and hygrosensory neurons)",
        "baseline": ("Karnataka ERA5-Land reference (Mandya, Belagavi, Mudhol; baseline slice 2015 to mid 2020); "
                     "dates in that slice are part of the baseline itself"),
        "readings": ("one ERA5-Land hourly reading per day at 09:00 UTC (14:30 IST); model reanalysis on a "
                     "~9 km grid, not a field sensor"),
    }


# --- the live-demo window -------------------------------------------------------------

def scan_path(place: str) -> Path:
    return Path(get_settings().flybrain_reference_cache_dir) / f"era5_daily_scores_{place.lower()}.json"


def scan(place: str) -> dict:
    """Score every day of the ERA5 data at `place` once (slow: ~0.36 s a day on the RTX 3050) and
    cache it; GET /api/flybrain/demo uses it to find the most anomalous 7-day window."""
    import json

    from backend.services import anomaly

    rows = _load()[place]
    ref = _reference()
    readings = [{ch: (r[ch] - ref["mins"][ch]) / (ref["maxs"][ch] - ref["mins"][ch]) for ch in CHANNELS}
                for r in rows]
    scores = anomaly._in_worker("score_many_live", _spec(), ref["mean"], ref["std"], readings)
    out = {"place": place, "threshold": ref["threshold"], "spec": list(_spec()),
           "days": [[str(r["date"]), round(float(s), 5)] for r, s in zip(rows, scores)]}
    p = scan_path(place)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out), encoding="utf-8")
    return out


def demo_window(place: str | None = None) -> dict:
    """The 7-day window with the highest mean daily score in the cached daily scans (every
    scanned place, or only `place`), scored live."""
    import json

    if place is not None and place not in PLACES:
        raise SimulationError(f"unknown place {place!r}: use one of {', '.join(PLACES)}")
    best = None
    scanned = []
    for pl in ([place] if place else PLACES):
        p = scan_path(pl)
        if not p.is_file():
            continue
        cached = json.loads(p.read_text(encoding="utf-8"))
        if cached.get("spec") != list(_spec()):
            continue                      # made with other FlyBrain settings: ignore
        dates = [date.fromisoformat(d) for d, _ in cached["days"]]
        sc = np.array([s for _, s in cached["days"]])
        means = np.convolve(sc, np.ones(WINDOW_DAYS) / WINDOW_DAYS, mode="valid")
        i = int(np.argmax(means))
        scanned.append({"place": pl, "days_scanned": len(dates), "from": str(dates[0]), "to": str(dates[-1]),
                        "days_above_threshold": int((sc > cached["threshold"]).sum()),
                        "best_window_start": str(dates[i]), "best_window_mean_score": round(float(means[i]), 4)})
        if best is None or means[i] > best[0]:
            best = (float(means[i]), pl, dates[i])
    if best is None:
        raise SimulationUnavailable("no daily scan with the current FlyBrain settings: run "
                                    "python scripts/flybrain/era5_daily_scan.py")
    mean, pl, start = best
    result = simulate(pl, start, start + timedelta(days=WINDOW_DAYS - 1))
    result["window_choice"] = {
        "rule": f"the {WINDOW_DAYS}-day window with the highest mean daily score in the daily scans",
        "window_mean_score_in_scan": round(mean, 4), "places_scanned": scanned,
        "places_not_scanned": [x for x in ([place] if place else PLACES) if x not in [d["place"] for d in scanned]],
    }
    return result
