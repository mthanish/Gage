"""Simulate readings on a graph (cached) and score them; shared by Parts 4 and 5.

Encoding is Gage's live SensorEncoder rule: a channel's normalised value v
drives each of its neurons at max(0, v) x rate_scale x 50 Hz; a neuron listed
under two channels takes the later channel's rate. Every reading is simulated
with Poisson seed SIM_SEED (Gage's scoring seed), so a reading's response is a
fixed function of its values. Spike counts are kept sparse, at every
checkpoint, under data/flybrain_cache/.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from fbsim import BatchLIF  # noqa: E402

CACHE = ROOT / "data" / "flybrain_cache"
SIM_SEED = 999
DT_S = 1e-4
CHECKPOINTS = (500, 1500, 3000)
RATE_SCALES = (2.0, 4.0, 8.0)
BATCH = 128
_graphs: dict = {}
_engines: dict = {}
TIMING: list = []          # (graph, readings, steps, seconds) of every simulation run


def _real_parts():
    from flycns.compiled import read_compiled

    g = read_compiled(ROOT / "data/malecns_compiled")
    return g["csr_indptr"], g["csr_indices"], g["csr_count"], g["neuron_sign"]


def _from_edges(pre, post, count, sign, n):
    """CSR (sorted by presynaptic neuron) with flycns's weight rule: sign of pre x count x w_syn."""
    from flycns.dynamics.lif import LIFParams

    order = np.argsort(pre, kind="stable")
    pre, post, count = pre[order], post[order], count[order]
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(pre, minlength=n), out=indptr[1:])
    w = sign[pre].astype(np.float64) * count.astype(np.float64) * LIFParams().w_syn_mv
    return indptr, post.astype(np.int64), w, n


def graph(kind: str):
    """'real', 'synthetic', 'random<seed>' (same neuron and connection counts, random endpoints; each
    neuron keeps its real sign; the real synapse counts shuffled over the connections) or
    'shuffled<seed>' (real graph, connection targets permuted: every neuron keeps its out- and in-degree
    and its outgoing weights)."""
    if kind not in _graphs:
        for k in [k for k in _graphs if k != "real"]:
            del _graphs[k]                                 # one control graph in memory at a time
        from backend.ai import flybrain

        if kind == "real":
            _graphs[kind] = flybrain.load_real_malecns(str(ROOT / "data/malecns_raw"),
                                                       str(ROOT / "data/malecns_compiled"))
        elif kind == "synthetic":
            _graphs[kind] = flybrain.build_synthetic_graph(n_neurons=2000, n_edges=15000)
        else:
            seed = int(kind.lstrip("randomshufled"))
            indptr, indices, count, sign = _real_parts()
            n, E = len(indptr) - 1, len(indices)
            rng = np.random.default_rng(seed)
            if kind.startswith("random"):
                pre = rng.integers(0, n, E)
                post = rng.integers(0, n, E)
                count = rng.permutation(count)
            else:
                pre = np.repeat(np.arange(n), np.diff(indptr))
                post = rng.permutation(indices)
            _graphs[kind] = _from_edges(pre, post, count, sign, n)
    return _graphs[kind]


def engine(kind: str) -> BatchLIF:
    if kind not in _engines:
        _engines.clear()
        import torch

        torch.cuda.empty_cache()
        g = graph(kind)
        _engines[kind] = BatchLIF(g[0], g[1], g[2])
    return _engines[kind]


def two_step(kind: str, inputs: np.ndarray) -> np.ndarray:
    indptr, indices = graph(kind)[0], graph(kind)[1]

    def out_of(src):
        parts = [indices[indptr[s]:indptr[s + 1]] for s in src]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)
    n1 = out_of(inputs)
    return np.union1d(np.union1d(inputs, n1), out_of(n1))


def encode(mapping: dict, channels, readings: list[dict], rate_scale: float):
    owner = {}
    for ch in channels:
        for nid in mapping[ch]:
            owner[int(nid)] = ch                     # later channel wins, as SensorEncoder
    act = np.array(sorted(owner), np.int64)
    rates = np.array([[max(0.0, r[owner[i]]) * rate_scale * 50.0 for i in act] for r in readings])
    return act, rates


HOT_C, COOL_C = 87, 80


def gpu_temperature() -> int | None:
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return int(out.split()[0])
    except Exception:
        return None


def cool_down() -> None:
    """Above HOT_C, wait (60 s at a time) until the GPU is back to COOL_C. Results are unaffected."""
    t = gpu_temperature()
    if t is None or t <= HOT_C:
        return
    print(f"GPU at {t} C (> {HOT_C} C): pausing until {COOL_C} C", flush=True)
    while t is not None and t > COOL_C:
        time.sleep(60)
        t = gpu_temperature()
    print(f"GPU at {t} C: resuming", flush=True)


def simulate(kind: str, mapping: dict, channels, readings: list[dict], rate_scale: float,
             tag: str, checkpoints=CHECKPOINTS) -> list[sp.csr_matrix]:
    """Spike counts (one sparse readings x neurons matrix per checkpoint)."""
    key = hashlib.sha256(json.dumps([kind, {c: list(map(int, mapping[c])) for c in channels}, list(channels),
                                     [[round(r[c], 9) for c in channels] for r in readings], rate_scale,
                                     list(checkpoints), SIM_SEED], sort_keys=True).encode()).hexdigest()[:16]
    path = CACHE / f"{tag}_{key}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return [sp.csr_matrix((z[f"d{i}"], z[f"i{i}"], z[f"p{i}"]), shape=tuple(z["shape"]))
                for i in range(len(checkpoints))]
    act, rates = encode(mapping, channels, readings, rate_scale)
    eng = engine(kind)
    parts = [[] for _ in checkpoints]
    t0 = time.time()
    batch = BATCH if kind == "real" else 2048      # the 2,000-neuron graph is bound by per-step overhead
    for s in range(0, len(readings), batch):
        cool_down()
        c = eng.run(act, rates[s:s + batch], SIM_SEED, list(checkpoints))
        for i in range(len(checkpoints)):
            parts[i].append(sp.csr_matrix(c[i]))
    TIMING.append((kind, len(readings), max(checkpoints), time.time() - t0))
    mats = [sp.vstack(p).tocsr() for p in parts]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, shape=np.array(mats[0].shape),
             **{f"{a}{i}": getattr(m, b) for i, m in enumerate(mats)
                for a, b in (("d", "data"), ("i", "indices"), ("p", "indptr"))})
    return mats


# ------------------------------------------------------------------ scores

def _dense(base: sp.csr_matrix, scored: sp.csr_matrix, readout: np.ndarray | None, steps: int):
    """Rates (Hz) on the columns that fire in any baseline or scored reading (others are 0 everywhere and
    contribute nothing to any score), restricted to the readout."""
    cols = np.union1d(np.unique(base.indices), np.unique(scored.indices))
    if readout is not None:
        cols = np.intersect1d(cols, readout)
    scale = 1.0 / (steps * DT_S)
    return base[:, cols].toarray() * scale, scored[:, cols].toarray() * scale, scale


def score_distance(Xb, Xs, floor):
    return np.linalg.norm(Xs - Xb.mean(0), axis=1)


def score_z(Xb, Xs, floor):
    # Spread floored at one spike per run: below that the baseline cannot resolve a neuron's variability.
    z = (Xs - Xb.mean(0)) / np.maximum(Xb.std(0), floor)
    return np.sqrt((z ** 2).mean(1)) if z.shape[1] else np.zeros(len(Xs))


def score_mahalanobis(Xb, Xs, floor, lam):
    """Squared distance under (1 - lam) S + lam D, S the baseline covariance and D its diagonal (variances
    floored at floor^2), inverted with the Woodbury identity (S has rank < number of baseline readings)."""
    m = len(Xb)
    mu = Xb.mean(0)
    Xc = Xb - mu
    d = lam * np.maximum(Xb.var(0, ddof=1), floor ** 2)
    U = np.sqrt((1 - lam) / (m - 1)) * Xc.T                    # p x m
    Ad = U / d[:, None]
    K = np.eye(m) + U.T @ Ad
    x = Xs - mu
    first = (x * x / d).sum(1)
    w = x @ Ad                                                  # n x m
    return first - np.einsum("ij,ij->i", w, np.linalg.solve(K, w.T).T)


SCORES = {"distance": lambda Xb, Xs, f: score_distance(Xb, Xs, f),
          "zscore": lambda Xb, Xs, f: score_z(Xb, Xs, f),
          "mahalanobis_0.1": lambda Xb, Xs, f: score_mahalanobis(Xb, Xs, f, 0.1),
          "mahalanobis_0.5": lambda Xb, Xs, f: score_mahalanobis(Xb, Xs, f, 0.5),
          "mahalanobis_0.9": lambda Xb, Xs, f: score_mahalanobis(Xb, Xs, f, 0.9)}


def score(base, scored, readout, steps, method):
    Xb, Xs, floor = _dense(base, scored, readout, steps)
    return SCORES[method](Xb, Xs, floor)


def gage_live_score(base, scored, steps):
    """The live FlyBrain score: RMS z over ALL neurons, spread + 1e-6."""
    n = base.shape[1]
    Xb, Xs, _ = _dense(base, scored, None, steps)
    z = (Xs - Xb.mean(0)) / (Xb.std(0) + 1e-6)
    return np.sqrt((z ** 2).sum(1) / n)


def auroc(normal_scores, anomaly_scores) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.zeros(len(normal_scores)), np.ones(len(anomaly_scores))]
    return float(roc_auc_score(y, np.r_[normal_scores, anomaly_scores]))
