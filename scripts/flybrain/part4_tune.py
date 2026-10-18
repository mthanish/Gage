"""Part 4: choose FlyBrain settings on the radish VALIDATION slice only.

    python scripts/flybrain/part4_tune.py
Grid: input rate scale x simulation length x readout x score (fbeval). Real
graph, mapping A seeds 0-4 (chosen by the mean validation AUROC over the five
seeds) and mapping B (chosen on its own); the synthetic graph is tuned the same
way, as a control. The test slice is not touched.
Writes test_runs/flybrain/part4_grid.json and part4_choice.json.

Seeds: baseline sample 0, validation normal sample 1, validation injection 11,
Poisson 999 (fbeval.SIM_SEED); mapping seeds as in part3_mapping.json.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fbdata  # noqa: E402
import fbeval  # noqa: E402

OUTDIR = fbdata.ROOT / "test_runs" / "flybrain"
N_BASE, N_VAL_NORMAL, N_VAL_PER_TYPE = 150, 150, 40
SEED_BASE, SEED_VAL, SEED_VAL_INJECT = 0, 1, 11
READOUTS = ("all", "two_step")


def radish_validation():
    df, _ = fbdata.load_radish()
    sp = fbdata.split(df)
    ch = fbdata.channels_of(df)
    norm = fbdata.norm_from(sp["baseline"], ch)
    b = sp["baseline"].iloc[fbdata.stratified(len(sp["baseline"]), N_BASE, SEED_BASE)]
    v = sp["validation"].iloc[fbdata.stratified(len(sp["validation"]), N_VAL_NORMAL, SEED_VAL)]
    anoms = fbdata.inject(sp["validation"], ch, norm, N_VAL_PER_TYPE, fbdata.EVENT_WINDOW["radish"],
                          SEED_VAL_INJECT)
    base = [norm({c: r[c] for c in ch}) for _, r in b.iterrows()]
    normals = [norm({c: r[c] for c in ch}) for _, r in v.iterrows()]
    kinds = [a["kind"] for a in anoms]
    return ch, base, normals + [norm({c: a[c] for c in ch}) for a in anoms], kinds, anoms


def evaluate(kind, maps, ch, base, scored, kinds, tag):
    n_norm = len(scored) - len(kinds)
    kinds = np.array(kinds)
    rows = []
    for mname, m in maps.items():
        inputs = np.unique(np.concatenate([np.asarray(m[c]) for c in ch]))
        ro_two = fbeval.two_step(kind, inputs)
        for rate in fbeval.RATE_SCALES:
            t = time.time()
            B = fbeval.simulate(kind, m, ch, base, rate, f"{tag}_base_{mname}")
            S = fbeval.simulate(kind, m, ch, scored, rate, f"{tag}_val_{mname}")
            print(f"{tag} {mname} rate {rate}: simulated {len(base) + len(scored)} in {time.time() - t:.0f}s",
                  flush=True)
            for ci, steps in enumerate(fbeval.CHECKPOINTS):
                for ro, method in itertools.product(READOUTS, fbeval.SCORES):
                    s = fbeval.score(B[ci], S[ci], None if ro == "all" else ro_two, steps, method)
                    nrm, an = s[:n_norm], s[n_norm:]
                    rows.append({"graph": kind, "mapping": mname, "rate_scale": rate, "steps": steps,
                                 "readout": ro, "score": method, "auroc": fbeval.auroc(nrm, an),
                                 "auroc_by_type": {k: fbeval.auroc(nrm, an[kinds == k])
                                                   for k in fbdata.ANOMALY_TYPES if (kinds == k).any()}})
                live = fbeval.gage_live_score(B[ci], S[ci], steps)
                rows.append({"graph": kind, "mapping": mname, "rate_scale": rate, "steps": steps,
                             "readout": "all", "score": "gage_live", "auroc": fbeval.auroc(live[:n_norm],
                                                                                            live[n_norm:])})
    return rows


def choose(rows, mappings):
    groups = {}
    for r in rows:
        if r["mapping"] in mappings and r["score"] != "gage_live":
            groups.setdefault((r["rate_scale"], r["steps"], r["readout"], r["score"]), []).append(r["auroc"])
    ranked = sorted(((float(np.mean(v)), -k[1], k) for k, v in groups.items() if len(v) == len(mappings)),
                    reverse=True)                     # ties: the shorter simulation
    best = ranked[0]
    return {"rate_scale": best[2][0], "steps": best[2][1], "readout": best[2][2], "score": best[2][3],
            "validation_auroc_mean": round(best[0], 4),
            "validation_auroc_per_mapping": [round(a, 4) for a in groups[best[2]]],
            "runner_up": [{"setting": list(k), "auroc_mean": round(a, 4)} for a, _, k in ranked[1:6]]}


def main():
    part3 = json.loads((OUTDIR / "part3_mapping.json").read_text(encoding="utf-8"))
    real_maps = part3["mappings"]
    ch, base, scored, kinds, anoms = radish_validation()
    from backend.ai.flybrain import SensorEncoder

    syn_maps = {f"A{s}": {c: SensorEncoder(n_neurons=2000, seed=s)._channel_neurons[c].tolist() for c in ch}
                for s in (0, 1, 2, 3, 4)}
    syn_maps["live7"] = {c: SensorEncoder(n_neurons=2000, seed=7)._channel_neurons[c].tolist() for c in ch}
    rows = evaluate("synthetic", syn_maps, ch, base, scored, kinds, "radish_syn")
    rows += evaluate("real", real_maps, ch, base, scored, kinds, "radish_real")
    a_maps = [f"A{s}" for s in (0, 1, 2, 3, 4)]
    choice = {
        "sizes": {"baseline": len(base), "validation_normal": len(scored) - len(kinds),
                  "validation_anomalies": {k: kinds.count(k) for k in fbdata.ANOMALY_TYPES},
                  "injections_value_unchanged": {k: sum(1 for a in anoms if a["kind"] == k and a["unchanged"])
                                                 for k in fbdata.ANOMALY_TYPES}},
        "live_setting_on_validation": {r["mapping"] + "/" + r["graph"]: round(r["auroc"], 4) for r in rows
                                       if r["score"] == "gage_live" and r["rate_scale"] == 4.0
                                       and r["steps"] == 1500},
        "simulation_timing": [{"graph": g, "readings": n, "steps": s, "seconds": round(t, 1),
                               "seconds_per_reading": round(t / n, 4)} for g, n, s, t in fbeval.TIMING],
    }
    rows_real = [r for r in rows if r["graph"] == "real"]
    rows_syn = [r for r in rows if r["graph"] == "synthetic"]
    choice["synthetic_mapping_A"] = choose(rows_syn, a_maps)
    choice["real_mapping_A"] = choose(rows_real, a_maps)
    choice["real_mapping_B"] = choose(rows_real, ["B"])
    (OUTDIR / "part4_grid.json").write_text(json.dumps(rows, indent=0), encoding="utf-8")
    (OUTDIR / "part4_choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in choice.items() if k != "simulation_timing"}, indent=1))


if __name__ == "__main__":
    main()
