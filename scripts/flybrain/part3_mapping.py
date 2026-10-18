"""Part 3: find thermo- and hygrosensory neurons in MaleCNS; build mappings A and B.

    python scripts/flybrain/part3_mapping.py
Writes test_runs/flybrain/part3_mapping.json (types, counts, the neuron indices
of every mapping, and the size of each two-step readout).

Mapping A (seeds 0-4): Gage's live SensorEncoder: each channel drives 20 random
neurons, drawn with numpy default_rng(seed) (channels in order temperature,
humidity, soil moisture).
Mapping B: temperature drives every neuron of class "thermosensory", humidity
every neuron of class "hygrosensory"; soil moisture has no fly equivalent and
drives 20 random non-sensory-class neurons drawn with default_rng(0).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.ai.flybrain import SensorEncoder  # noqa: E402

COMPILED = ROOT / "data/malecns_compiled"
OUT = ROOT / "test_runs/flybrain/part3_mapping.json"
A_SEEDS = (0, 1, 2, 3, 4)
SOIL_B_SEED = 0
PER_CHANNEL = 20


def two_step(indptr, indices, inputs):
    """Inputs, plus every neuron one or two synaptic steps downstream of them."""
    def out_of(src):
        return np.unique(np.concatenate([indices[indptr[s]:indptr[s + 1]] for s in src] or [np.zeros(0, int)]))
    n1 = out_of(inputs)
    n2 = out_of(n1)
    return np.union1d(np.union1d(inputs, n1), n2)


def main():
    from flycns.compiled import read_compiled

    g = read_compiled(COMPILED)
    meta = json.loads((COMPILED / "manifest.json").read_text(encoding="utf-8"))
    types, classes = meta["strings"]["type"], meta["strings"]["class"]
    ntype = np.array([types[i] for i in g["neuron_type"]], dtype=object)
    ncls = np.array([classes[i] for i in g["neuron_class"]], dtype=object)
    indptr, indices = g["csr_indptr"], g["csr_indices"]
    n = len(indptr) - 1
    outdeg = np.diff(indptr)
    rep = {"class_values_matching": sorted(c for c in classes if re.search(r"thermo|hygro", c, re.I))}
    rep["type_values_matching_keywords"] = sorted(t for t in types if re.search(r"thermo|hygro|^TRN|^HRN", t, re.I))
    found = {}
    for cls in ("thermosensory", "hygrosensory"):
        idx = np.flatnonzero(ncls == cls)
        u, c = np.unique(ntype[idx], return_counts=True)
        found[cls] = {"neurons": int(len(idx)), "types": {str(a): int(b) for a, b in zip(u, c)},
                      "out_degree_median": float(np.median(outdeg[idx])), "indices": idx.tolist(),
                      "sign": {str(s): int(v) for s, v in zip(*np.unique(g["neuron_sign"][idx], return_counts=True))}}
    rep["found"] = found
    import pandas as pd

    ann = pd.read_feather(ROOT / "data/malecns_raw/body-annotations-male-cns-v1.0-minconf-0.5.feather",
                          columns=["flywireType", "type", "class", "superclass"])
    acs = ann[ann.flywireType == "AC neuron"]
    rep["flywire_AC_neurons_not_used"] = {
        "neurons": int(len(acs)), "malecns_type": sorted(acs["type"].dropna().unique().tolist()),
        "malecns_class": sorted(acs["class"].dropna().unique().tolist()),
        "superclass": sorted(acs["superclass"].dropna().unique().tolist()),
        "why": "FlyWire calls them AC (internal thermosensors); MaleCNS gives them no sensory class"}

    maps = {}
    for s in A_SEEDS:
        enc = SensorEncoder(n_neurons=n, seed=s, neurons_per_channel=PER_CHANNEL)
        maps[f"A{s}"] = {ch: enc._channel_neurons[ch].tolist() for ch in enc.channels}
    sensory = set(found["thermosensory"]["indices"]) | set(found["hygrosensory"]["indices"])
    if found["thermosensory"]["neurons"] and found["hygrosensory"]["neurons"]:
        rng = np.random.default_rng(SOIL_B_SEED)
        pool = np.setdiff1d(np.arange(n), np.array(sorted(sensory)))
        maps["B"] = {"temperature": found["thermosensory"]["indices"],
                     "humidity": found["hygrosensory"]["indices"],
                     "soil_moisture": rng.choice(pool, size=PER_CHANNEL, replace=False).tolist()}
    rep["mappings"] = maps
    rep["mapping_stats"] = {}
    for name, m in maps.items():
        for chans in (("temperature", "humidity", "soil_moisture"), ("temperature", "humidity")):
            inputs = np.unique(np.concatenate([np.asarray(m[c]) for c in chans]))
            ro = two_step(indptr, indices, inputs)
            rep["mapping_stats"][f"{name}/{len(chans)}ch"] = {
                "driven_neurons": int(len(inputs)), "readout_two_step": int(len(ro)),
                "driven_out_degree_median": float(np.median(outdeg[inputs])),
                "driven_with_no_outgoing": int((outdeg[inputs] == 0).sum())}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("mappings", "found")}, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "indices"} for k, v in found.items()}, indent=1))


if __name__ == "__main__":
    main()
