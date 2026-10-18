"""Check the delivery-chunking fix in BatchLIF (backend/ai/flybrain_batch.py).

    python scripts/flybrain/part5_engine_fix_check.py
1. Parity: with MAX_DELIVER forced tiny (chunking every step), BatchLIF still gives
   flycns LIFTorch's spike counts (real graph, mapping B, rate 8, 1500 steps, seed 999).
2. The readings that stalled: the first 128 jute test readings on random graph seed 0,
   mapping B, Part 4 setting; time and peak GPU memory.
Writes test_runs/flybrain/part5_engine_fix_check.json.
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

from backend.ai import flybrain_batch  # noqa: E402


def main():
    from flycns.dynamics.lif import Drive, LIFTorch

    out = {}
    maps = json.loads((fbdata.ROOT / "test_runs/flybrain/part3_mapping.json").read_text(encoding="utf-8"))["mappings"]
    ch = ("temperature", "humidity", "soil_moisture")
    reading = {"temperature": 0.5, "humidity": 0.7, "soil_moisture": 0.3}
    act, rates = fbeval.encode(maps["B"], ch, [reading], 8.0)
    g = fbeval.graph("real")
    ref = LIFTorch(g[0], g[1], g[2]).run(steps=1500, drive=Drive(activate=dict(zip(act.tolist(), rates[0]))),
                                         seed=999).spike_counts()
    torch.cuda.empty_cache()
    flybrain_batch.MAX_DELIVER = 5_000
    c = fbeval.engine("real").run(act, rates, 999, [1500])[0, 0]
    out["parity_tiny_chunks"] = {"max_deliver": 5_000, "total_spikes_liftorch": int(ref.sum()),
                                 "total_spikes_batch": int(c.sum()),
                                 "neurons_identical": int((ref == c).sum()), "neurons": int(len(ref))}
    flybrain_batch.MAX_DELIVER = 4_000_000

    df, _ = fbdata.load_jute()
    sp = fbdata.split(df)
    norm = fbdata.norm_from(sp["baseline"], ch)
    test = sp["test"]
    tst = [norm({c2: float(r[c2]) for c2 in ch}) for _, r in test.iloc[:128].iterrows()]
    act, rates = fbeval.encode(maps["B"], ch, tst, 8.0)
    eng = fbeval.engine("random0")
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    cts = eng.run(act, rates, 999, [1500])[0]
    torch.cuda.synchronize()
    out["jute_random0_first_128_test"] = {
        "seconds": round(time.time() - t, 1), "gpu_peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "mean_spikes_per_reading": round(float(cts.sum(1).mean()), 1),
        "max_normalised_input": round(float(max(max(r.values()) for r in tst)), 3)}
    anoms = fbdata.inject(test, ch, norm, 60, fbdata.EVENT_WINDOW["jute"], 12)    # Part 5's test injections
    for kind in fbdata.ANOMALY_TYPES:
        rs = [norm({c2: a[c2] for c2 in ch}) for a in anoms if a["kind"] == kind]
        act, rates = fbeval.encode(maps["B"], ch, rs, 8.0)
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        cts = eng.run(act, rates, 999, [1500])[0]
        torch.cuda.synchronize()
        out[f"jute_random0_injected_{kind}"] = {
            "readings": len(rs), "seconds": round(time.time() - t, 1),
            "gpu_peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "mean_spikes_per_reading": round(float(cts.sum(1).mean()), 1),
            "max_normalised_input": round(float(max(max(r.values()) for r in rs)), 3)}
        print(kind, out[f"jute_random0_injected_{kind}"], flush=True)
    p = fbdata.ROOT / "test_runs/flybrain/part5_engine_fix_check.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
