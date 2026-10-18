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

## Part 5: fair evaluation on the test slices (16-17 October 2026)

Run: `python scripts/flybrain/part5_eval.py` → `test_runs/flybrain/part5_results.json`,
`scores_<dataset>_{test,validation}.csv` (every raw score), `figures/`; log
`part5_run.log` (earlier attempts `part5_run_attempt1-3.log`, `part5_stdout.txt`).
Seeds: baseline sample 0, validation sample 1, test sample 2, test injection 12,
IsolationForest 0, control graphs 0-4, Poisson 999. Settings: Part 4, unchanged.

- **Sizes:** radish 150 baseline, 150 validation, 300 sampled normal test readings
  (of 6,408; full slice estimated 8.24 h), 60 injected per type (14 of the 60
  stuck injections equal the true value). Jute: full test slice, 1,571 normal,
  60 per type. Grapevine: 379 normal test days, 75 real mildew-event days, 60
  per type for spike, drift, stuck (no soil channel, so no impossible type).
- **Controls** use mapping B (the validation winner) at its setting. Random
  graph: same 166,700 neurons and 25,582,938 connections, random endpoints, each
  neuron's real sign kept, real synapse counts shuffled. Its total signed weight
  differs from the real graph (9,296,637 vs 7,645,777 for seed 0) because
  out-degrees change. Shuffled graph: connection targets permuted; every
  neuron's in- and out-degree and outgoing weights unchanged (checked).
- **Engine change during Part 5:** spike deliveries are split into pieces of at
  most 4,000,000 connections per GPU call. With pieces of 5,000 the batched
  engine still equals flycns's LIFTorch on all 166,700 neurons (116,164 spikes;
  `part5_engine_fix_check.json`).
- **Interruptions (no result lost; every simulation is cached):** (1) restarted
  as a detached process on request; (2) the laptop slept 15:04-18:03 on 16
  October and was slow while idle: the same 60 jute stuck readings took
  11,584 s then and 14.2 s when rerun awake (`part5_engine_fix_check.json`); the
  script now asks Windows not to idle-sleep; (3) a Modern Standby transition
  and power-source change at 19:04 sent the console Ctrl+C: restarted with
  pythonw and no console; (4) the laptop was shut down for heat: a 2-minute
  pause after each simulated control run and a GPU guard (pause above 87 C until
  80 C) were added. The guard never triggered; the GPU read 75 C at 14:54 on 17
  October.

Results, injected anomalies, AUROC (mean, sd over 5 seeds where seeded):

| Dataset | real A | real B | random | shuffled | z-score | IsolationForest |
|---|---|---|---|---|---|---|
| radish | 0.8551 (0.0131) | 0.8328 | 0.8538 (0.0015) | 0.8447 (0.0053) | 0.8579 | 0.8347 |
| jute | 0.7541 (0.0483) | 0.7841 | 0.6800 (0.0057) | 0.6702 (0.011) | 0.8028 | 0.7564 |
| grapevine | 0.7669 (0.0297) | 0.7828 | 0.7639 (0.0034) | 0.7919 (0.0057) | 0.7996 | 0.7976 |

Wilcoxon signed-rank, two-sided, 60 paired AUROCs (3 datasets x anomaly types or
real events x 5 seeds): real B vs random p = 0.0026 (median difference +0.0234;
real higher in 35, control in 20, 5 ties); real B vs shuffled p = 0.1359
(+0.0078; 33 / 22 / 5); real B vs real A p = 0.6509 (-0.0015; 24 / 31 / 5).
Full tables: docs/FLYBRAIN_RESULTS.md.

## Part 6: FlyBrain on the real graph inside Gage (17 October 2026)

Code: `backend/ai/flybrain_live.py` (worker side), `backend/ai/flybrain_batch.py`
(engine), `backend/services/anomaly.py`, `backend/config.py`,
`frontend/js/dashboard.js`, `.env.example`. Tests: `tests/test_flybrain_real.py`
→ `test_runs/flybrain/part6_tests.json`; API check
`scripts/flybrain/part6_api_check.py` → `part6_api_check.json`; regressions
`part6_selftest.txt`, `part6_validate_pipeline.txt`, `part6_check_security.txt`.

- **Graph and settings:** FLYBRAIN_GRAPH=malecns uses the real graph with mapping
  B (the validation winner) at rate 8, 1500 steps, two-step readout, z-score.
  Loaded once per worker process on the first scored reading, never at startup.
  The synthetic graph stays available (FLYBRAIN_GRAPH=synthetic). No silent
  fallback: if the real graph or the reference data is missing, nothing is
  scored and the status says why.
- **Baseline:** the farm's own clean normal readings once there are 2000 over
  14 days (earlier 70 % baseline, later 30 % validation); until then a
  reference baseline. Readings before FLYBRAIN_EXCLUDE_BEFORE=2026-10-01 (the
  bench test) never enter a farm baseline. Normalisation uses the baseline's
  own range; threshold = p99 of that baseline's validation scores.
- **Reference baseline:** default FLYBRAIN_REFERENCE=karnataka_era5 (ERA5-Land,
  not downloaded: no CDS key, see OPEN_ITEMS.md); `radish` is the other option
  and is identical to the Part 5 radish baseline (same rows and seeds). Until
  the ERA5 data exists, the default gives no score and says the reference data
  is missing; all tests below ran with FLYBRAIN_REFERENCE=radish.
- **Alerts:** FLYBRAIN_RADISH_TEST_AUROC=0.8328 (real graph, mapping B, radish
  test, part5_results.json) is at least 0.7, so FlyBrain may raise alerts. Below
  0.7 it would store and show scores as information only.
- **Live score scale:** the live z-score averages over the whole readout; the
  evaluation averaged over the neurons that fired. A constant factor per
  baseline: rankings and AUROC are the same, the threshold numbers are not
  (radish p99: 0.2335 live, 0.6868 in Part 5).
- **Tests (radish reference, real graph, GPU):**
  - median radish reading (28.5 C, 76.4 %, 78 %): score 0.1814 vs threshold
    0.2335, not flagged; same reading with temperature +6 SD (38.21 C): 0.2786,
    flagged, one anomaly alert opened. PASS.
  - server with an empty reference cache, uploads every 0.25 s while FlyBrain
    fitted (150 + 150 simulations) and scored: 336 uploads, all HTTP 200, p50
    41.4 ms, p95 73.3 ms, max 276.0 ms; first score stored after 99.6 s. PASS.
  - API (`GET /farm/1/anomaly`): graph, mapping and its description, settings,
    baseline source and its description, alert mode and reason, threshold and
    last score all present. The dashboard page loads (HTTP 200); the card was
    not viewed in a browser (no browser in this session).
- **Regressions:** `python -m backend.selftest` all passed (its FlyBrain check now
  pins FLYBRAIN_GRAPH=synthetic, since .env selects the real graph);
  `validate_pipeline.py` 24 / 24; `check_security.py` no failures.

## Part 7: report (17 October 2026)

Run: `python scripts/flybrain/part7_tables.py` → `test_runs/flybrain/part7_tables.md`
(every table generated from `part5_results.json`), assembled with the written
conclusions into [FLYBRAIN_RESULTS.md](FLYBRAIN_RESULTS.md). KNOWN_LIMITATIONS.md
and OPEN_ITEMS.md updated to match. The ERA5-Land sugarcane region dataset has
no results (not downloaded: no CDS key).

## Part 8: ERA5-Land data in, first stuck-sensor rule (17 October 2026, commit 4850de6)

- The prepared ERA5-Land file `data/public/era5_land/era5_land_karnataka.csv`
  (gitignored) was read and cleaned: 96,432 hourly rows per place, 2015-2025,
  nothing dropped (`part2_era5.json`).
- A first stuck-sensor rule (`backend/services/stuck_sensor.py`, status only, its own
  dashboard card): 12 identical readings in a row. It flagged 51.4 % of the node's
  soil readings and 65.5 % of radish soil readings (`part8_stuck_rule.json`,
  `part8_stuck_run_lengths.json`).
- The Karnataka reference fit failed with CUDA out of memory: the GPU was held by
  FlyBrain workers left behind by earlier test servers (`part8_era5_reference_check*`).

## Part 9: Karnataka reference fitted, stuck windows in hours, alerts only on own baseline (17 October 2026)

- **Leftover workers:** test servers stopped with `terminate()` left their FlyBrain
  worker processes running (about 14 GB of committed memory between them; one fit
  failed with "not enough memory"). Stopped; `anomaly.shutdown()` now ends the
  worker process, and the tests stop the whole server process tree.
- **Karnataka reference** fitted and tested as the default (`part6_tests.json`):
  median reference reading 0.1816 vs threshold 0.2432 not flagged; +6 SD
  temperature 0.2739 flagged, 0 alerts; uploads during a full fit and scoring 368,
  all HTTP 200, p95 70.3 ms. Clean ERA5 files regenerated with the committed loader
  are byte-identical to the ones the fit used.
- **Reference scale check** (`part8_reference_check.py` → `part8_reference_check.json`;
  bench readings used only as a scale check, never for settings or a baseline): 173
  real probe readings above the Karnataka threshold 90 times (52.02 %), above the
  radish threshold 64 times (36.99 %).
- **Alerts only on the farm's own baseline:** on a reference baseline the score is
  information only. Own-baseline test: 2100 readings over 14.6 days, spike 0.8647 vs
  threshold 0.863, flagged, 1 alert.
- **Stuck-sensor windows in hours** (`part9_stuck_durations.py` →
  `part9_stuck_durations.json`; runs broken by gaps over 60 minutes; shortest window
  under 2 % on radish and the node): temperature 1 h, humidity 30 min, soil moisture
  12 h. Flag rates: radish 0.398 % / 0 % / 0 %, node 0 % / 0 % / 0 %, jute and
  grapevine 0 %. 20 unit tests (`tests/test_stuck_sensor.py`).
- **Regressions:** selftest all passed (`part9_selftest.txt`); `validate_pipeline.py`
  24 / 24 (`part9_validate_pipeline.txt`); `check_security.py` no failures
  (`part9_check_security.txt`).
- The ERA5-Land Part 5 evaluation was not run (deliberately).
