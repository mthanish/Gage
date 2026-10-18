"""Part 4: seconds per reading on the GPU for the chosen settings, and the 4-hour rule.

    python scripts/flybrain/part4_timing.py
Times 256 radish validation readings (2 batches of 128, not cached) on the real
graph for the chosen mapping-A and mapping-B settings, then estimates the GPU
time to score each dataset's FULL test slice (all rows + injected anomalies)
with all 16 graph runs of Part 5. Above 4 hours, Part 5 uses a fixed stratified
sample. Writes test_runs/flybrain/part4_timing.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fbdata  # noqa: E402
import fbeval  # noqa: E402
import part4_tune  # noqa: E402

LIMIT_H = 4.0
N_TIME = 256
TEST_PER_TYPE = 60


def main():
    out_dir = fbdata.ROOT / "test_runs/flybrain"
    choice = json.loads((out_dir / "part4_choice.json").read_text(encoding="utf-8"))
    maps = json.loads((out_dir / "part3_mapping.json").read_text(encoding="utf-8"))["mappings"]
    ch, base, scored, kinds, _ = part4_tune.radish_validation()
    readings = (scored * 2)[:N_TIME]
    eng = fbeval.engine("real")
    res = {}
    for fam, mname in (("real_mapping_A", "A0"), ("real_mapping_B", "B")):
        s = choice[fam]
        act, rates = fbeval.encode(maps[mname], ch, readings, s["rate_scale"])
        eng.run(act, rates[:8], fbeval.SIM_SEED, [50])
        torch.cuda.synchronize()
        t = time.time()
        for i in range(0, N_TIME, fbeval.BATCH):
            eng.run(act, rates[i:i + fbeval.BATCH], fbeval.SIM_SEED, [s["steps"]])
        torch.cuda.synchronize()
        el = time.time() - t
        res[fam] = {"setting": {k: s[k] for k in ("rate_scale", "steps", "readout", "score")},
                    "readings": N_TIME, "batch": fbeval.BATCH, "seconds": round(el, 1),
                    "seconds_per_reading": round(el / N_TIME, 4)}
    # Part 5 runs: real A x5 and B x1 at their settings, plus 10 control graphs (random x5,
    # shuffled x5) at the winning mapping's setting; controls are assumed to cost the same.
    win = ("real_mapping_A" if choice["real_mapping_A"]["validation_auroc_mean"]
           >= choice["real_mapping_B"]["validation_auroc_mean"] else "real_mapping_B")
    per_reading_all_maps = (5 * res["real_mapping_A"]["seconds_per_reading"]
                            + res["real_mapping_B"]["seconds_per_reading"] + 10 * res[win]["seconds_per_reading"])
    est = {}
    for name, loader in fbdata.LOADERS.items():
        df, _ = loader()
        test = fbdata.split(df)["test"]
        n_types = 4 if "soil_moisture" in fbdata.channels_of(df) else 3
        n = len(test) + n_types * TEST_PER_TYPE
        hours = n * per_reading_all_maps / 3600
        est[name] = {"test_rows": len(test), "injected": n_types * TEST_PER_TYPE, "readings": n,
                     "estimated_hours_all_16_graph_runs": round(hours, 2), "use_sample": hours > LIMIT_H}
    out = {"timing": res, "seconds_per_reading_all_16_graph_runs": round(per_reading_all_maps, 4),
           "full_test_estimates": est, "limit_hours": LIMIT_H,
           "gpu": torch.cuda.get_device_name(0)}
    (out_dir / "part4_timing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
