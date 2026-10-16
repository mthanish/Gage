"""Public sensor datasets for the FlyBrain evaluation: load, clean, split, inject.

Every dataset becomes a time-ordered frame with columns
t, temperature, humidity, soil_moisture (NaN if the dataset has none), event
(1 = a real labelled event, grapevine only). Cleaning rules (applied in order,
counted in part2_data.json):
  R1 rows from a device named as a test device are dropped (radish "sensor-test")
  R2 rows the source itself marks invalid are dropped (radish is_valid = FALSE)
  R3 impossible values are dropped: temperature outside [-20, 60] C, humidity or
     soil moisture outside [0, 100] %
  R4 soil moisture exactly 0 is dropped (a disconnected capacitive probe; Gage's
     live service does not score soil-0 readings either)
  R5 repeated timestamps: the first row is kept
Splits are by time: first 50 % baseline, next 20 % validation, last 30 % test.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PUB = ROOT / "data" / "public"
CHANNELS = ("temperature", "humidity", "soil_moisture")
SPLIT = (0.5, 0.2, 0.3)
LIMITS = {"temperature": (-20.0, 60.0), "humidity": (0.0, 100.0), "soil_moisture": (0.0, 100.0)}
PRIMARY_RADISH_DEVICE = "DVC-E08CFE365C50"
# Drift and stuck-sensor length in readings, about 1 hour for the minute/10-second
# series and 1 week for the daily grapevine series.
EVENT_WINDOW = {"radish": 60, "jute": 360, "grapevine": 7}


def _clean(df: pd.DataFrame, channels, counts: dict) -> pd.DataFrame:
    counts["rows_before_R3"] = len(df)
    bad = np.zeros(len(df), bool)
    for ch in channels:
        lo, hi = LIMITS[ch]
        b = (df[ch] < lo) | (df[ch] > hi) | df[ch].isna()
        counts[f"R3_impossible_{ch}"] = int(b.sum())
        bad |= b.to_numpy()
    df = df[~bad]
    counts["R3_dropped"] = int(bad.sum())
    if "soil_moisture" in channels:
        z = (df.soil_moisture == 0).to_numpy()
        runs, i = [], 0
        while i < len(z):
            if z[i]:
                j = i
                while j < len(z) and z[j]:
                    j += 1
                runs.append(j - i)
                i = j
            else:
                i += 1
        counts["R4_soil_zero_dropped"] = int(z.sum())
        counts["R4_soil_zero_runs"] = {"count": len(runs), "longest": max(runs) if runs else 0}
        df = df[~z]
    dup = df.t.duplicated(keep="first").to_numpy()
    counts["R5_duplicate_time_dropped"] = int(dup.sum())
    df = df[~dup]
    counts["rows_after"] = len(df)
    return df.sort_values("t", kind="stable").reset_index(drop=True)


def load_radish(device: str = PRIMARY_RADISH_DEVICE) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(PUB / "radish" / "Raw Dataset of Radish Microgreens.csv")
    c = {"rows_raw_all_devices": len(raw), "devices": raw.device_id.value_counts().to_dict()}
    r1 = raw.device_id == "sensor-test"
    c["R1_test_device_dropped"] = int(r1.sum())
    raw = raw[~r1]
    r2 = ~raw.is_valid.astype(bool)
    c["R2_marked_invalid_dropped"] = int(r2.sum())
    raw = raw[~r2]
    # received_at is the server clock; device_timestamp has 1970 values on resets.
    df = pd.DataFrame({"t": pd.to_datetime(raw.received_at.str[:23]),
                       "temperature": raw.temperature, "humidity": raw.humidity,
                       "soil_moisture": raw.soil_moisture, "device": raw.device_id})
    c["rows_per_device_after_R1_R2"] = df.device.value_counts().to_dict()
    df = df[df.device == device].drop(columns="device")
    c["device_used"] = device
    df["event"] = 0
    return _clean(df, CHANNELS, c), c


def load_jute() -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(PUB / "jute" / "Summer Jute Environmental Sensor Dataset from Bangladesh.csv")
    c = {"rows_raw": len(raw)}
    df = pd.DataFrame({"t": pd.to_datetime(raw.DateTime), "temperature": raw.Temperature,
                       "humidity": raw.Humidity, "soil_moisture": raw.Soil_moisture, "event": 0})
    return _clean(df, CHANNELS, c), c


def load_grapevine() -> tuple[pd.DataFrame, dict]:
    files = sorted((PUB / "grapevine" / "environmental_data" / "env_data").glob("*_original_*"))
    raw = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    c = {"files": [f.name for f in files], "rows_raw": len(raw),
         "labels": {k: int(raw[k].sum()) for k in ("down_mildew", "powdery_mildew", "botrytis", "erysiphe")}}
    ev = ((raw.down_mildew > 0) | (raw.powdery_mildew > 0)).astype(int)
    df = pd.DataFrame({"t": pd.to_datetime(raw.date, format="%m/%d/%Y"), "temperature": raw.air_temp,
                       "humidity": raw.air_hum, "soil_moisture": np.nan, "event": ev})
    out = _clean(df, CHANNELS[:2], c)
    c["event_rows_after_cleaning"] = int(out.event.sum())
    return out, c


LOADERS = {"radish": load_radish, "jute": load_jute, "grapevine": load_grapevine}


def channels_of(df: pd.DataFrame) -> tuple[str, ...]:
    return tuple(ch for ch in CHANNELS if df[ch].notna().any())


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    n = len(df)
    a, b = int(n * SPLIT[0]), int(n * (SPLIT[0] + SPLIT[1]))
    return {"baseline": df.iloc[:a].reset_index(drop=True), "validation": df.iloc[a:b].reset_index(drop=True),
            "test": df.iloc[b:].reset_index(drop=True)}


def stratified(n_rows: int, k: int, seed: int) -> np.ndarray:
    """k row positions, one drawn at random from each of k equal time strata."""
    if k >= n_rows:
        return np.arange(n_rows)
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, n_rows, k + 1).astype(int)
    return np.array([rng.integers(edges[i], max(edges[i] + 1, edges[i + 1])) for i in range(k)])


@dataclass
class Norm:
    mins: dict
    maxs: dict
    std: dict
    soil_p99: float | None

    def __call__(self, x: dict) -> dict:
        return {ch: (x[ch] - self.mins[ch]) / (self.maxs[ch] - self.mins[ch])
                if self.maxs[ch] > self.mins[ch] else 0.5 for ch in self.mins}


def norm_from(baseline: pd.DataFrame, channels) -> Norm:
    b = baseline[baseline.event == 0]
    return Norm({c: float(b[c].min()) for c in channels}, {c: float(b[c].max()) for c in channels},
                {c: float(b[c].std()) for c in channels},
                float(b.soil_moisture.quantile(0.99)) if "soil_moisture" in channels else None)


ANOMALY_TYPES = ("spike", "drift", "stuck", "impossible")


def inject(slice_df: pd.DataFrame, channels, norm: Norm, n_per_type: int, window: int,
           seed: int) -> list[dict]:
    """Anomalous copies of readings drawn from `slice_df` (event-free rows only).
    spike: one channel moved by 6 baseline standard deviations (sign random);
    drift: one channel offset by 4 SD x (j+1)/window, j the position within a
      window-long linear ramp (the reading is one point of a slow drift);
    stuck: one channel holds the value it had window/2 .. 2 x window readings
      earlier; impossible: soil moisture at the baseline 99th percentile (very
      wet) with humidity 5 % (needs soil moisture; skipped otherwise).
    Values are clipped to the physical limits."""
    rng = np.random.default_rng(seed)
    rows = slice_df[slice_df.event == 0]
    pos_all = rows.index.to_numpy()
    out = []
    for kind in ANOMALY_TYPES:
        if kind == "impossible" and "soil_moisture" not in channels:
            continue
        for _ in range(n_per_type):
            i = int(rng.choice(pos_all[pos_all >= 2 * window])) if kind == "stuck" else int(rng.choice(pos_all))
            x = {ch: float(slice_df.at[i, ch]) for ch in channels}
            ch = channels[int(rng.integers(len(channels)))]
            original = x[ch]
            sign = 1.0 if rng.random() < 0.5 else -1.0
            if kind == "spike":
                x[ch] += sign * 6 * norm.std[ch]
            elif kind == "drift":
                j = int(rng.integers(window))
                x[ch] += sign * 4 * norm.std[ch] * (j + 1) / window
            elif kind == "stuck":
                back = int(rng.integers(window // 2, 2 * window + 1))
                x[ch] = float(slice_df.at[i - back, ch])
            else:
                x["soil_moisture"], x["humidity"] = norm.soil_p99, 5.0
            for c2 in channels:
                lo, hi = LIMITS[c2]
                x[c2] = float(min(max(x[c2], lo), hi))
            out.append({"kind": kind, "row": i, "channel": ch if kind != "impossible" else "soil+humidity",
                        "unchanged": kind != "impossible" and x[ch] == original, **x})
    return out
