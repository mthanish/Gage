# FlyBrain run log (branch `flybrain-real`)

Every run, its seeds and where its output is. Numbers come from the files named.
Interpreter: Python 3.14, torch 2.12.0+cu130, flycns 0.7.0, RTX 3050 6 GB.

## Part 1: build the real connectome (15 October 2026)

Run: `python scripts/flybrain/part1_build.py` → `test_runs/flybrain/part1_build.json`,
`test_runs/flybrain/part1_stdout.txt`. No random seeds (deterministic compile).

- **Which tables the graph needs** (flycns 0.7.0, `release/malecns_v1.py`,
  `compile_malecns_v1`): `annotations` (which neurons are kept, type, side),
  `transmitters` (each neuron's sign: excitatory, inhibitory or none) and
  `weights` (the connections and synapse counts that become the CSR graph). The
  fourth table, `synapses` (13,061,489,098 bytes), is read only when
  `synapse_centroids_for_missing=True`, to give a position to neurons with no
  soma location. Connections never come from it. It was not downloaded.
- **Reuse:** `D:\Zaids Work\_gage_build_tmp` holds no tables (only pip
  folders and `flycns.log`). All three tables were found in `models/malecns/raw`
  with SHA-256 equal to flycns's locked hashes, and hard-linked into
  `data/malecns_raw` (no second copy). Nothing was downloaded.
- **Compile:** `data/malecns_compiled`, 56.2 s, without synapse positions.
- **Graph:** 166,700 neurons; 25,582,938 connections carrying 124,177,617 synapses.
  - Connections from excitatory neurons 15,418,584 (60.27 %), from inhibitory
    neurons 9,862,789 (38.55 %), from neurons with no clear transmitter 301,565
    (1.18 %, weight 0). By synapse count: 60.77 % excitatory, 38.38 % inhibitory.
  - Neurons: 104,951 excitatory, 59,649 inhibitory, 2,100 unclear.

## Part 2: public sensor data (15 October 2026)

Run: `python scripts/flybrain/part2_data.py` → `test_runs/flybrain/part2_data.json`;
clean copies in `data/public/clean/`. No random seeds (deterministic).

- All three sources downloaded without blocking (Mendeley public API, Zenodo
  via curl; Zenodo refused Python's default client with HTTP 403, curl worked).
  Checksums match the published SHA-256 (Mendeley) and MD5 (Zenodo).
- Clean rows: radish (device DVC-E08CFE365C50) 21,359; jute 5,235; grapevine
  1,511 days. Data cards and rules: [FLYBRAIN_DATA.md](FLYBRAIN_DATA.md).

## Part 3: sensors to fly neurons (15 October 2026)

Run: `python scripts/flybrain/part3_mapping.py` → `test_runs/flybrain/part3_mapping.json`
(types, counts, the exact neuron indices of every mapping, readout sizes).
Seeds: mapping A 0, 1, 2, 3, 4 (numpy `default_rng`, Gage's `SensorEncoder`);
mapping B soil channel 0.

- **Found by the MaleCNS `class` annotation** (all excitatory, cholinergic sign +1):
  - thermosensory, 25 neurons: TRN_VP1m 11, TRN_VP2 7, TRN_VP3a 6, TRN_VP3b 1
  - hygrosensory, 66 neurons: HRN_VP4 28, HRN_VP1d 18, HRN_VP5 12, HRN_VP1l 8
  - The same eight type names are the only `TRN_`/`HRN_` types. The 4 neurons
    FlyWire calls "AC neuron" (internal thermosensors) are typed `aDT4` in
    MaleCNS with no sensory class, so they are not used.
- **Mapping A** (5 seeds): each channel drives 20 random neurons (Gage's live
  encoder), 60 driven neurons with three channels.
- **Mapping B:** temperature → the 25 thermosensory neurons, humidity → the 66
  hygrosensory neurons, all of a channel's neurons at the same rate. **Soil
  moisture has no fly equivalent**: it drives 20 fixed random neurons outside
  these two classes (seed 0). Hot and cold cells (e.g. VP2 vs VP3) get the same
  drive; the mapping does not model their opposite tuning.
- **Two-step readout** (inputs plus everything one or two synapses downstream):
  mapping A 142,050–152,277 neurons (almost the whole graph), mapping B 136,339
  with soil, 42,783 for the two-channel grapevine data.

## Part 4: settings chosen on radish validation (15-16 October 2026)

Runs (in order): `part4_engine_check.py` → `part4_engine_check.json`;
`part4_tune.py` → `part4_grid.json`, `part4_choice.json`, `part4_stdout.txt`;
`part4_timing.py` → `part4_timing.json`; `part4_gage_check.py` → `part4_gage_check.json`.
Seeds: baseline sample 0, validation sample 1, validation injection 11, Poisson
999 for every reading, mapping seeds as Part 3, live encoder seed 7.

- **Engine:** `scripts/flybrain/fbsim.py` runs flycns's LIF step for many readings
  at once on the GPU, with flycns's own counter-based Poisson events. Same
  drive and seed as flycns's `LIFTorch`: identical spike counts on all 166,700
  neurons (2,085 spikes each). 1500 steps: `LIFTorch` 2.97 s per reading,
  batched 0.206 s per reading at batch 128.
- **Data:** radish validation slice only. 150 baseline readings, 150 validation
  normal readings, 40 injected anomalies of each of 4 types (8 of the 40 stuck
  injections equal the true value).
- **Grid:** input rate scale 2 / 4 / 8 (x50 Hz per unit), length 500 / 1500 /
  3000 steps (one 3000-step run, counts read at each length), readout all
  neurons / two-step, score distance / per-neuron z (spread floored at one
  spike per run) / Mahalanobis with shrinkage 0.1, 0.5, 0.9.
- **Chosen, mapping A** (mean validation AUROC over seeds 0-4): rate 8, 500
  steps, two-step readout, distance; AUROC 0.8146 (per seed 0.7936, 0.824,
  0.8205, 0.809, 0.8258).
- **Chosen, mapping B:** rate 8, 1500 steps, two-step readout, z-score; AUROC
  0.8393. **B is better on validation**, so the Part 5 controls and Gage use B.
- **The old live setting** (rate 4, 1500 steps, RMS z with a 1e-6 floor) on the
  real graph, same validation set: AUROC 0.544-0.7621 for mapping A seeds,
  0.7751 for B.
- **GPU time, chosen settings:** mapping A 0.0929 s, mapping B 0.3633 s per
  reading (batch 128, RTX 3050). Scoring the full test slices with all 16 graph
  runs of Part 5 would take radish 8.24 h, jute 2.24 h, grapevine 0.79 h:
  radish uses a fixed stratified sample of 300 normal test readings, the
  others the full slice.
- **Gage reading 534** (bench test, not a real farm; reported only, never used
  to choose settings). Farm 1 now has 634 readings, 183 clean, 165 clean normal;
  live procedure (40 baseline, 60 held-out, p99 threshold). Flagged by mapping A
  seeds 0, 1, 2, 4; not by A3 (2114.5 vs threshold 3911.3) or B (1.087 vs
  1.239). Reading 299 was itself in the baseline/held-out sample, so its
  "normal" result is not independent.
