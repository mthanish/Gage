"""Check BatchLIF against flycns's LIFTorch on the real graph, and time both.

    python scripts/flybrain/part4_engine_check.py
Writes test_runs/flybrain/part4_engine_check.json. Seeds: encoder 7 (Gage's
live SensorEncoder), Poisson 999 (Gage's scoring seed).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fbsim import BatchLIF  # noqa: E402

from backend.ai import flybrain  # noqa: E402


def main():
    from flycns.dynamics.lif import Drive, LIFTorch

    out = {}
    t0 = time.time()
    graph = flybrain.load_real_malecns(str(ROOT / "data/malecns_raw"), str(ROOT / "data/malecns_compiled"))
    out["graph_load_seconds"] = round(time.time() - t0, 1)
    indptr, indices, w, n = graph
    enc = flybrain.SensorEncoder(n_neurons=n)
    drive = enc.encode({"temperature": 0.5, "humidity": 0.7, "soil_moisture": 0.3})
    act = np.array(sorted(drive.activate))
    rates = np.array([[drive.activate[i] for i in act]])
    steps = 1500

    ref = LIFTorch(indptr, indices, w)
    ref.run(steps=50, drive=drive, seed=999)            # warm-up
    torch.cuda.synchronize(); t = time.time()
    r = ref.run(steps=steps, drive=drive, seed=999)
    torch.cuda.synchronize()
    out["liftorch_seconds_per_reading"] = round(time.time() - t, 2)
    c_ref = r.spike_counts()
    del ref
    torch.cuda.empty_cache()

    eng = BatchLIF(indptr, indices, w)
    eng.run(act, rates, 999, [50])
    torch.cuda.synchronize(); t = time.time()
    c_b = eng.run(act, rates, 999, [steps])[0, 0]
    torch.cuda.synchronize()
    out["batch_B1_seconds"] = round(time.time() - t, 2)
    out["same_drive_seed_comparison"] = {
        "steps": steps,
        "total_spikes_liftorch": int(c_ref.sum()), "total_spikes_batch": int(c_b.sum()),
        "neurons_firing_liftorch": int((c_ref > 0).sum()), "neurons_firing_batch": int((c_b > 0).sum()),
        "neurons_with_identical_count": int((c_ref == c_b).sum()), "neurons": int(n),
        "max_abs_count_difference": int(np.abs(c_ref.astype(int) - c_b.astype(int)).max()),
    }
    timing = {}
    for B in (16, 64, 128):
        rb = np.repeat(rates, B, axis=0)
        torch.cuda.synchronize(); t = time.time()
        cb = eng.run(act, rb, 999, [steps])
        torch.cuda.synchronize()
        el = time.time() - t
        timing[B] = {"seconds": round(el, 2), "seconds_per_reading": round(el / B, 4),
                     "all_rows_equal_B1": bool((cb[0] == c_b[None, :]).all()),
                     "gpu_peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    out["batch_timing_1500_steps"] = timing
    p = ROOT / "test_runs/flybrain/part4_engine_check.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
