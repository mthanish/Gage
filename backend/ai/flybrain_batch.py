"""Batched GPU version of flycns's LIF step (flycns.dynamics.lif.LIFTorch).

Same constants, same step order (groups, thresholds, delayed synapses into g with
refractory neurons discarding input, Poisson events into v, resets), and the
same counter-based Poisson events (flycns.rng.hash3 of seed, neuron, step).
The only difference: B readings advance together, so one GPU step serves B
simulations. Spike counts are snapshotted at several step counts, so one run
gives the firing rates for every shorter simulation length too.

Checked against LIFTorch by scripts/flybrain/part4_engine_check.py (identical spike counts).
"""
from collections import deque

import numpy as np
import torch
from flycns.dynamics.lif import LIFParams
from flycns.rng import event_threshold, hash3

MAX_DELIVER = 4_000_000      # connections delivered per GPU call (bounds temporary memory)


class BatchLIF:
    def __init__(self, indptr, indices, weights_mv, params: LIFParams | None = None, device=None):
        self.p = params or LIFParams()
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        device = self.dev
        self.n = len(indptr) - 1
        self.indptr = torch.as_tensor(np.asarray(indptr, np.int64), device=device)
        self.indices = torch.as_tensor(np.asarray(indices, np.int64), device=device)
        self.weights = torch.as_tensor(np.asarray(weights_mv, np.float32), device=device)
        self.out_degree = torch.diff(self.indptr)

    def run(self, act: np.ndarray, rates_hz: np.ndarray, seed: int, checkpoints: list[int],
            readout: np.ndarray | None = None) -> np.ndarray:
        """act: driven neurons (n_act,), the same for every reading; rates_hz: (B, n_act).
        Every reading uses Poisson seed `seed` (flycns's hash, so identical to a
        LIFTorch run with that seed and drive). Returns spike counts
        (len(checkpoints), B, n_readout) as int32, counted from step 0."""
        p = self.p
        a, bdec, c = p.decay()
        B = rates_hz.shape[0]
        n, dev = self.n, self.dev
        steps = max(checkpoints)
        act = np.asarray(act, np.int64)
        # Poisson events for every reading, step and driven neuron, exactly as flycns.
        thr = np.array([[event_threshold(float(r), p.dt_ms / 1000.0) for r in row] for row in rates_hz],
                       dtype=np.uint64)                                          # (B, n_act)
        h = hash3(seed, act[None, :], np.arange(steps, dtype=np.int64)[:, None]).astype(np.uint64)  # (steps, n_act)
        events = torch.as_tensor(h[None, :, :] < thr[:, None, :], device=dev)    # (B, steps, n_act)
        act_t = torch.as_tensor(act, device=dev)

        # A refractory neuron was reset to v_rst = v0 with g = 0 and discards all
        # input, so the free-running update leaves it unchanged and it cannot
        # cross threshold: the "unless refractory" masks on v and g are no-ops.
        # Only incoming deliveries and Poisson events need the mask.
        assert p.v_rst_mv == p.v0_mv and p.adaptation_mv == 0.0
        refractory = torch.full((n,), p.refractory_steps, dtype=torch.int32, device=dev)
        refractory[act_t] = 0                                   # driven neurons: no refractory period
        v = torch.full((B, n), p.v0_mv, device=dev)
        g = torch.zeros((B, n), device=dev)
        gc = torch.empty((B, n), device=dev)
        last = torch.full((B, n), -(10**9), dtype=torch.int32, device=dev)
        counts = torch.zeros((B, n), dtype=torch.int32, device=dev)
        empty = torch.zeros(0, dtype=torch.int64, device=dev)
        pending = deque([empty] * p.delay_steps)
        kick = p.w_syn_mv * p.f_poi
        snaps = []
        cps = sorted(set(checkpoints))
        ro = None if readout is None else torch.as_tensor(np.asarray(readout, np.int64), device=dev)
        gflat = g.view(-1)
        for k in range(steps):
            # v0 + (v - v0) * a + g * c, in flycns's operation order
            torch.mul(g, c, out=gc)
            v.sub_(p.v0_mv).mul_(a).add_(p.v0_mv).add_(gc)
            g.mul_(bdec)
            spike = v > p.v_th_mv
            last.masked_fill_(spike, k)
            pending.append(torch.nonzero(spike.view(-1)).flatten())
            sp = pending.popleft()
            if sp.numel():
                i = sp % n
                lengths = self.out_degree[i]
                total = int(lengths.sum())
                if total:
                    # Deliver in pieces of at most MAX_DELIVER connections: a step with heavy
                    # activity would otherwise need several GB of temporary index arrays.
                    if total <= MAX_DELIVER:
                        cuts = [(0, len(sp))]
                    else:
                        cum = torch.cumsum(lengths, 0).cpu().numpy()
                        edges = np.searchsorted(cum, np.arange(MAX_DELIVER, cum[-1], MAX_DELIVER), side="right")
                        bounds = [0, *sorted(set(int(e) for e in edges if 0 < e < len(sp))), len(sp)]
                        cuts = list(zip(bounds[:-1], bounds[1:]))
                    for lo, hi in cuts:
                        ii, ll = i[lo:hi], lengths[lo:hi]
                        tot = total if (lo, hi) == (0, len(sp)) else int(ll.sum())
                        if not tot:
                            continue
                        base = torch.repeat_interleave(self.indptr[ii] - torch.cumsum(ll, 0) + ll, ll,
                                                       output_size=tot)
                        offsets = base + torch.arange(tot, device=dev)
                        rowb = torch.repeat_interleave(sp[lo:hi] // n, ll, output_size=tot)
                        gflat.index_add_(0, rowb * n + self.indices[offsets], self.weights[offsets])
                    g.masked_fill_((k - last) < refractory, 0.0)     # refractory (incl. just spiked) discard
            free_act = ((k - last[:, act_t]) >= refractory[act_t]) & ~spike[:, act_t]
            v[:, act_t] += (events[:, k, :] & free_act).float() * kick
            v.masked_fill_(spike, p.v_rst_mv)
            g.masked_fill_(spike, 0.0)
            counts += spike
            if k + 1 in cps:
                snaps.append((counts if ro is None else counts[:, ro]).clone().cpu().numpy())
        order = [cps.index(cp) for cp in checkpoints]
        return np.stack([snaps[i] for i in order])
