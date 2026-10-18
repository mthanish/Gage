"""Real-graph FlyBrain, run inside the FlyBrain worker process (flybrain_worker.py).

Graph: the compiled MaleCNS v1.0 connectome (flycns), simulated with the batched
GPU engine (flybrain_batch.BatchLIF, spike-for-spike identical to flycns's
LIFTorch). Loaded once per worker process, on first use, never at server start.

Encoding (Gage's SensorEncoder rule): a channel's normalised value v drives each
of its neurons at max(0, v) x rate_scale x 50 Hz. Mapping "B": temperature ->
every neuron of MaleCNS class "thermosensory", humidity -> class "hygrosensory",
soil moisture (no fly equivalent) -> 20 fixed random other neurons (seed 0).
Mapping "A<seed>": 20 random neurons per channel. Every reading uses Poisson seed
999, so a reading's response is a fixed function of its values.

Score: per-neuron z-score of the firing rates over the readout neurons (spread
floored at one spike per run), root-mean-square; or the Euclidean distance from
the baseline mean. Settings were chosen on radish validation data
(test_runs/flybrain/part4_choice.json).
"""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

SIM_SEED = 999
DT_S = 1e-4
BATCH = 128
_state: dict = {}


def _mapping(name: str, n: int, compiled_dir: str) -> dict:
    from flycns.compiled import read_compiled

    if name.startswith("A"):
        from backend.ai.flybrain import SensorEncoder

        enc = SensorEncoder(n_neurons=n, seed=int(name[1:]))
        return {ch: enc._channel_neurons[ch] for ch in enc.channels}
    meta = json.loads((Path(compiled_dir) / "manifest.json").read_text(encoding="utf-8"))
    classes = np.array(meta["strings"]["class"], dtype=object)[read_compiled(Path(compiled_dir))["neuron_class"]]
    thermo = np.flatnonzero(classes == "thermosensory")
    hygro = np.flatnonzero(classes == "hygrosensory")
    if not len(thermo) or not len(hygro):
        raise RuntimeError("mapping B needs MaleCNS thermosensory and hygrosensory neurons; none found")
    pool = np.setdiff1d(np.arange(n), np.array(sorted(set(thermo) | set(hygro))))
    soil = np.random.default_rng(0).choice(pool, size=20, replace=False)
    return {"temperature": thermo, "humidity": hygro, "soil_moisture": soil}


def _setup(spec: tuple) -> dict:
    """spec = ("malecns", raw_dir, compiled_dir, mapping, rate_scale, steps, readout, score)."""
    if spec not in _state:
        from backend.ai import flybrain
        from backend.ai.flybrain_batch import BatchLIF

        _state.clear()
        _, raw, compiled, mapping, *_ = spec
        indptr, indices, w, n = flybrain.load_real_malecns(raw, compiled)
        m = _mapping(mapping, n, compiled)
        inputs = np.unique(np.concatenate([np.asarray(v) for v in m.values()]))
        if spec[6] == "two_step":
            def out_of(src):
                return np.unique(np.concatenate([indices[indptr[s]:indptr[s + 1]] for s in src]))
            n1 = out_of(inputs)
            readout = np.union1d(np.union1d(inputs, n1), out_of(n1))
        else:
            readout = np.arange(n)
        _state[spec] = {"engine": BatchLIF(indptr, indices, w), "mapping": m, "readout": readout, "n": n}
    return _state[spec]


def _rates(spec: tuple, readings: list[dict]) -> np.ndarray:
    st = _setup(spec)
    rate_scale, steps = spec[4], spec[5]
    owner = {}
    for ch in ("temperature", "humidity", "soil_moisture"):
        if ch in readings[0]:
            for nid in st["mapping"][ch]:
                owner[int(nid)] = ch
    act = np.array(sorted(owner), np.int64)
    rates = np.array([[max(0.0, r[owner[i]]) * rate_scale * 50.0 for i in act] for r in readings])
    out = [st["engine"].run(act, rates[i:i + BATCH], SIM_SEED, [steps], readout=st["readout"])[0]
           for i in range(0, len(readings), BATCH)]
    return np.concatenate(out).astype(np.float32) / (steps * DT_S)


def _scores(spec: tuple, X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    if spec[7] == "distance":
        return np.linalg.norm(X - mean, axis=1)
    floor = 1.0 / (spec[5] * DT_S)          # one spike per run
    z = (X - mean) / np.maximum(std, floor)
    return np.sqrt((z ** 2).mean(axis=1))


def fit(spec: tuple, base: list[dict], val: list[dict]) -> dict:
    Xb = _rates(spec, base)
    mean, std = Xb.mean(0), Xb.std(0)
    return {"mean": mean, "std": std, "val_scores": _scores(spec, _rates(spec, val), mean, std).tolist()}


def score(spec: tuple, mean: np.ndarray, std: np.ndarray, reading: dict) -> float:
    return float(_scores(spec, _rates(spec, [reading]), mean, std)[0])


# ------------------------------------------------------------------ reference baseline

def _stratified(n_rows: int, k: int, seed: int) -> np.ndarray:
    """k row positions, one drawn at random from each of k equal time strata (as the evaluation)."""
    if k >= n_rows:
        return np.arange(n_rows)
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, n_rows, k + 1).astype(int)
    return np.array([rng.integers(edges[i], max(edges[i] + 1, edges[i + 1])) for i in range(k)])


def reference(spec: tuple, name: str, csv_paths: list[str], cache_dir: str, n_base: int, n_val: int) -> dict:
    """A reference baseline from public data (cleaned files from scripts/flybrain/part2_*.py,
    columns t, temperature, humidity, soil_moisture). Each file (one site) is split by time
    on its own: first 50 % baseline slice, next 20 % validation slice; the slices of all
    files are pooled. Normalisation range = the pooled baseline slice; n_base / n_val
    readings drawn as in the evaluation (seeds 0 and 1). For the single radish file this
    is exactly the Part 5 radish baseline. Cached on disk."""
    paths = [Path(p) for p in csv_paths]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{name} reference data not found ({', '.join(missing)}): see "
                                "docs/FLYBRAIN_DATA.md for the download and cleaning scripts")
    key = hashlib.sha256(json.dumps([list(spec[3:]), [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                                     n_base, n_val]).encode()).hexdigest()[:16]
    cache = Path(cache_dir) / f"{name}_reference_{key}.npz"
    if cache.is_file():
        z = np.load(cache, allow_pickle=False)
        info = json.loads(str(z["info"]))
        return {"mean": z["mean"], "std": z["std"], "val_scores": z["val_scores"].tolist(), **info}
    ch = ("temperature", "humidity", "soil_moisture")
    base_slice, val_slice, n_rows = [], [], 0
    for path in paths:
        with path.open(encoding="utf-8") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: datetime.fromisoformat(r["t"]))
        rows = [{c: float(r[c]) for c in ch} for r in rows]
        a, b = int(len(rows) * 0.5), int(len(rows) * 0.7)
        base_slice += rows[:a]
        val_slice += rows[a:b]
        n_rows += len(rows)
    rows = range(n_rows)
    mins = {c: min(r[c] for r in base_slice) for c in ch}
    maxs = {c: max(r[c] for r in base_slice) for c in ch}

    def nz(r):
        return {c: (r[c] - mins[c]) / (maxs[c] - mins[c]) for c in ch}
    base = [nz(base_slice[i]) for i in _stratified(len(base_slice), n_base, 0)]
    val = [nz(val_slice[i]) for i in _stratified(len(val_slice), n_val, 1)]
    fitted = fit(spec, base, val)
    info = {"mins": mins, "maxs": maxs, "rows": len(rows), "n_base": len(base), "n_val": len(val),
            "files": [p.name for p in paths]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, mean=fitted["mean"], std=fitted["std"], val_scores=np.array(fitted["val_scores"]),
             info=json.dumps(info))
    return {**fitted, **info}
