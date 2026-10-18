"""Part 4 check: does the real graph, with the chosen settings, now flag Gage's reading 534?

    python scripts/flybrain/part4_gage_check.py
Reads storage/observations.db READ-ONLY. Repeats the live service's procedure
for farm 1 (services/anomaly.fit_farm): clean rows (soil-0 runs >= 3, all-zero
rows), normal = no alert threshold tripped, min/max from the clean history,
40 baseline + 60 held-out normal readings drawn with default_rng(1), threshold =
99th percentile of the held-out scores. Then scores reading 299 (normal) and
534 (30.5 C, 88 %, soil 16 %). Only the FlyBrain settings change.
Writes test_runs/flybrain/part4_gage_check.json.
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fbeval  # noqa: E402

ROOT = fbeval.ROOT
CH = ("temperature", "humidity", "soil_moisture")
ZERO_RUN, BASE, HELD = 3, 40, 60
HUM_MAX, SOIL_MIN, TEMP_MAX = 85.0, 20.0, 40.0


def farm_rows():
    c = sqlite3.connect(f"file:{ROOT / 'storage/observations.db'}?mode=ro", uri=True)
    rows = c.execute("select id, temperature, humidity, soil_moisture from sensor_readings where farm_id=1 and "
                     "temperature is not null and humidity is not null and soil_moisture is not null "
                     "order by timestamp").fetchall()
    c.close()
    return [{"id": r[0], "temperature": r[1], "humidity": r[2], "soil_moisture": r[3]} for r in rows]


def clean(hist):
    bad = [all(r[c] == 0 for c in CH) for r in hist]
    i = 0
    while i < len(hist):
        if hist[i]["soil_moisture"] == 0:
            j = i
            while j < len(hist) and hist[j]["soil_moisture"] == 0:
                j += 1
            if j - i >= ZERO_RUN:
                for k in range(i, j):
                    bad[k] = True
            i = j
        else:
            i += 1
    return [r for r, b in zip(hist, bad) if not b]


def main():
    choice = json.loads((ROOT / "test_runs/flybrain/part4_choice.json").read_text(encoding="utf-8"))
    part3 = json.loads((ROOT / "test_runs/flybrain/part3_mapping.json").read_text(encoding="utf-8"))
    hist = farm_rows()
    cl = clean(hist)
    normal = [r for r in cl if r["humidity"] <= HUM_MAX and r["soil_moisture"] >= SOIL_MIN
              and r["temperature"] <= TEMP_MAX]
    mins = {c: min(r[c] for r in cl) for c in CH}
    maxs = {c: max(r[c] for r in cl) for c in CH}
    nz = lambda r: {c: (r[c] - mins[c]) / (maxs[c] - mins[c]) for c in CH}  # noqa: E731
    order = np.random.default_rng(1).permutation(len(normal))
    base = [normal[i] for i in order[:BASE]]
    held = [normal[i] for i in order[BASE:BASE + HELD]]
    targets = {r["id"]: r for r in cl if r["id"] in (299, 534)}
    out = {"rows": len(hist), "clean": len(cl), "normal": len(normal),
           "reading_299_in_baseline_or_heldout": any(r["id"] == 299 for r in base + held),
           "targets": {k: {c: v[c] for c in CH} for k, v in targets.items()}, "results": {}}
    from backend.ai.flybrain import SensorEncoder

    configs = {f"{m}/chosen": ("real", part3["mappings"][m], choice["real_mapping_A" if m != "B" else
                                                                   "real_mapping_B"]) for m in part3["mappings"]}
    live7 = {c: SensorEncoder(n_neurons=166700, seed=7)._channel_neurons[c].tolist() for c in CH}
    configs["live7/live"] = ("real", live7, {"rate_scale": 4.0, "steps": 1500, "readout": "all",
                                             "score": "gage_live"})
    for name, (kind, m, s) in configs.items():
        ck = (s["steps"],)
        scored = [nz(r) for r in held] + [nz(targets[299]), nz(targets[534])]
        B = fbeval.simulate(kind, m, CH, [nz(r) for r in base], s["rate_scale"], "gage1_base", ck)[0]
        S = fbeval.simulate(kind, m, CH, scored, s["rate_scale"], "gage1_scored", ck)[0]
        if s["score"] == "gage_live":
            sc = fbeval.gage_live_score(B, S, s["steps"])
        else:
            ro = None if s["readout"] == "all" else fbeval.two_step(kind, np.unique(np.concatenate(
                [np.asarray(m[c]) for c in CH])))
            sc = fbeval.score(B, S, ro, s["steps"], s["score"])
        thr = float(np.percentile(sc[:HELD], 99))
        out["results"][name] = {"setting": s, "threshold_p99_heldout": thr,
                                "score_299": float(sc[HELD]), "flag_299": bool(sc[HELD] > thr),
                                "score_534": float(sc[HELD + 1]), "flag_534": bool(sc[HELD + 1] > thr),
                                "rank_534_among_heldout_plus_534": int((sc[:HELD] < sc[HELD + 1]).sum()) + 1}
        print(name, out["results"][name], flush=True)
    (ROOT / "test_runs/flybrain/part4_gage_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
