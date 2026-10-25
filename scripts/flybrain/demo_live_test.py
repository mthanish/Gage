"""Prove the live FlyBrain alert before the demo.

Builds a short "normal" field baseline from synthetic room-stable readings on the
REAL MaleCNS graph (your GPU), exactly as backend/services/anomaly._fit_live does,
then scores a fresh normal reading and a water-sprinkle reading against it.

PASS means the sprinkle scores above the calibrated threshold and the normal
reading does not. Run from the repo root in your Windows Python env:

    python scripts/flybrain/demo_live_test.py
"""
import types

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import numpy as np

from backend.config import get_settings
from backend.services import anomaly

CH = ("temperature", "humidity", "soil_moisture")


def R(temperature, humidity, soil_moisture):
    return types.SimpleNamespace(
        temperature=float(temperature),
        humidity=float(humidity),
        soil_moisture=float(soil_moisture),
    )


def main():
    s = get_settings()
    spec = anomaly._live_spec()
    rng = np.random.default_rng(0)

    # Room-stable normal field: temp ~28 C, humidity ~68 %, soil ~40 %, small sensor noise.
    N = 120
    normal = [R(28 + rng.normal(0, 0.6),
                68 + rng.normal(0, 1.2),
                40 + rng.normal(0, 1.5)) for _ in range(N)]

    cut = int(len(normal) * 0.7)
    base_slice, val_slice = normal[:cut], normal[cut:]
    mins = {c: min(getattr(r, c) for r in base_slice) for c in CH}
    maxs = {c: max(getattr(r, c) for r in base_slice) for c in CH}
    base = [anomaly._normalise(base_slice[i], mins, maxs)
            for i in anomaly._stratified(len(base_slice), s.flybrain_live_baseline_size, 0)]
    val = [anomaly._normalise(val_slice[i], mins, maxs)
           for i in anomaly._stratified(len(val_slice), s.flybrain_live_validation_size, 1)]

    print("fitting baseline on the real MaleCNS graph (this runs on your GPU)...")
    fitted = anomaly._in_worker("fit_live", spec, base, val)
    threshold = float(np.percentile(fitted["val_scores"], s.flybrain_threshold_percentile))

    normal_reading = R(28.2, 67.5, 40.5)      # a fresh normal reading
    sprinkle = R(28.0, 69.0, 72.0)            # water sprinkle: soil jumps to 72 %

    ns = anomaly._in_worker("score_live", spec, fitted["mean"], fitted["std"],
                            anomaly._normalise(normal_reading, mins, maxs))
    ss = anomaly._in_worker("score_live", spec, fitted["mean"], fitted["std"],
                            anomaly._normalise(sprinkle, mins, maxs))

    print()
    print(f"mapping={spec[3]}  rate_scale={spec[4]}  sim_steps={spec[5]}")
    print(f"baseline readings: {len(base)}   validation readings: {len(val)}")
    print(f"threshold (p{s.flybrain_threshold_percentile:g}) = {threshold:.4f}")
    print(f"normal reading  score = {ns:.4f}  -> {'ALERT' if ns > threshold else 'normal'}")
    print(f"water sprinkle  score = {ss:.4f}  -> {'ALERT' if ss > threshold else 'normal'}")
    ok = ss > threshold and ns <= threshold
    print()
    print("RESULT:", "PASS  (sprinkle flagged, normal stays clean)" if ok
          else "NEEDS TUNING  (tell Claude the three numbers above)")
    anomaly.shutdown()


if __name__ == "__main__":
    main()
