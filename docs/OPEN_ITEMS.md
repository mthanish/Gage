# Open items

Things that are not finished, or that need someone with access, a decision or
hardware. Each says what was seen and where the evidence is.

## From the real-connectome FlyBrain pass (branch flybrain-real, October 2026)

### The task instructions arrived in two pieces (resolved)
- The first message stopped in the middle of Part 5; the rest (Parts 5-7) came
  later and replaces the stop-gap comparison set noted here earlier. Part 5 now
  compares, on the same readings: the real graph with mappings A and B; a random
  graph with the same neuron and connection counts (5 seeds); the real graph
  with links shuffled so every neuron keeps its number of links (5 seeds); a
  z-score baseline and IsolationForest. Metrics: AUROC, AUPRC, recall at 1 %
  false alarms, overall and per anomaly type, mean and spread over seeds, and
  a Wilcoxon signed-rank test of the real graph against each control.
  Results: docs/FLYBRAIN_RESULTS.md.
- Reading 534 (farm 1) came from the old bench test, not a real farm. It is
  scored and reported, but never used to choose settings.

### ERA5-Land data: on disk, reference baseline built (resolved); evaluation still to run
- The download was blocked on 16 October (no Copernicus CDS key). On 17 October
  the data arrived already converted, as one file:
  data/public/era5_land/era5_land_karnataka.csv (+ _DATA_CARD.md): Mandya,
  Belagavi, Mudhol, hourly 2015-2025, 96,432 hours each, in C and %. It is
  gitignored (the `data/` rule) and not committed. No CDS key is needed any more.
- scripts/flybrain/fbdata.py reads the combined file (per-site downloads still
  work if they ever appear); `python scripts/flybrain/part2_era5.py` cleaned it
  with the usual rules: nothing dropped, 96,432 rows per site
  (test_runs/flybrain/part2_era5.json), written to data/public/clean/era5_<site>.csv.
- **The reference baseline itself is not fitted yet.** The files the live service
  reads for FLYBRAIN_REFERENCE=karnataka_era5 now exist, so nothing is "missing"
  any more; the first farm that needs the reference triggers the fit (150 baseline
  + 150 validation readings on the real graph, then cached in
  data/flybrain_reference/). The end-to-end check on 17 October
  (`FLYBRAIN_REFERENCE=karnataka_era5 python scripts/flybrain/part6_api_check.py
  part8_era5_reference_check.json`) stopped with **"CUDA error: out of memory"**:
  the 6 GB RTX 3050 was already held by four other FlyBrain workers that this
  pass did not start (a Gage server on port 8091 started 15:35, and three
  orphaned workers started 15:28-15:32, their parent processes gone). Each
  loads the 25.6 M-connection graph. Evidence: the check's server log
  (CUDA OOM in the reference fit) and part8_era5_reference_check.json.
- To finish: stop those processes (or reboot), then rerun the command above and
  `python -m pytest tests/test_flybrain_real.py -s`. Not done on the CPU instead:
  the CPU engine has never been checked against the GPU engines (only GPU vs GPU,
  part4_engine_check.json), and the reference cache key doesn't include the
  engine, so a CPU-fitted reference would be reused silently by the GPU server.
- **Still open: the Part 5 evaluation on the three sites has not been run.**
  `python scripts/flybrain/part5_eval.py` would add them with the Part 4 settings
  (nothing tuned on them). It runs 16 graph variants (mapping A x 5 seeds,
  mapping B, random x 5, shuffled x 5), and for long series uses its 300-reading
  test sample. Estimate, not measured: about 840 simulated readings per site
  (150 baseline + 150 validation + 300 test + 240 injected) x 16 runs x 0.36 s on
  the RTX 3050 = about 1.3 GPU hours per site, about 4 for all three. Until it runs
  there are no ERA5 results in FLYBRAIN_RESULTS.md.
- Caveat for the reference: ERA5-Land is model reanalysis on a ~9 km grid, not a
  field sensor. Its soil moisture is volumetric water content, not the ESP32
  probe's calibrated percentage (data card note 1); each channel is normalised to
  its own baseline range, so the score is relative, but a farm's first scores are
  against a smoother, irrigation-blind picture of the region.

### Stuck-sensor rule: 12 in a row is too short for slow channels (decision needed)
- Added as asked (backend/services/stuck_sensor.py, GET /farm/{id}/stuck-sensors,
  its own dashboard card): a channel is flagged when its latest 12 readings are
  exactly equal. It catches simulated stuck faults that last at least 12 readings
  (60/60 on radish, jute and the ERA5 sites; 0/60 on daily grapevine, whose
  7-reading faults are too short). Evidence: test_runs/flybrain/part8_stuck_rule.json.
- But normal readings repeat far more often than that on this hardware, because
  values arrive rounded (soil moisture in whole percent) and change slowly. Share
  of normal readings the rule would flag:

  | Data | temperature | humidity | soil moisture |
  |---|---|---|---|
  | Gage's own node (demo-node-1, 634 readings) | 18.5 % | 0.6 % | 51.4 % |
  | radish (same ESP32 + DHT22 + capacitive probe) | 11.9 % | 0.0 % | 65.5 % |
  | ERA5 Mandya / Belagavi / Mudhol | 0 % | 0 % | 6.3 / 3.6 / 12.8 % |
  | jute (10-second readings) | 0 % | 0 % | 0 % |

  On 17 October the rule flags demo-node-1's soil moisture right now.
- Run length needed to stay under 1 % false flags
  (test_runs/flybrain/part8_stuck_run_lengths.json): humidity 12 everywhere;
  temperature 46 (Gage node) / 38 (radish); soil moisture 157 (Gage node) /
  496 (radish) / 22-197 (ERA5). A repeat count can't tell a stuck soil probe from
  soil that isn't changing.
- Until decided, the card says "same value N readings in a row" and that a value
  that genuinely isn't changing does the same, rather than "sensor broken".
  Options: per-channel lengths (e.g. humidity 12, temperature ~50, soil moisture
  by time, not count), or flag soil moisture only if it doesn't move after an
  event that must move it (irrigation, rain).

### Set FLYBRAIN_EXCLUDE_BEFORE when the node goes into a field
- The ESP32 node has never been installed in a real field (confirmed 16 October
  2026): every reading before 2026-10-01 is bench test data, and
  FLYBRAIN_EXCLUDE_BEFORE=2026-10-01 keeps it out of any farm baseline.
- When the node is installed, set FLYBRAIN_EXCLUDE_BEFORE to the installation
  date so the readings from October's tests are left out too. Until the farm
  has 2000 clean readings over 14 days, FlyBrain uses the radish reference
  baseline.

### Radish dataset: two of the four described files are not public
- Mendeley lists only "Raw Dataset of Radish Microgreens.csv" and "Radish
  Microgreens Training Dataset.csv" for https://data.mendeley.com/datasets/3cppktpvwj
  (version 1); the evaluation and labelled files the description mentions are
  not in the file list. Not needed here (own split, own injected anomalies).

## From the finishing pass (October 2026)

### Q8 acceptance note conflicts with today's date
- The acceptance note says Q8 ("What is the FRP for sugarcane this season...")
  must answer ₹355/quintal for 2025-26. The knowledge base also lists
  ₹365/quintal approved for 2026-27, and the current date is October 2026, so
  "this season" is 2026-27. In test_runs/part2_questions.json Gage answered ₹365
  and 14 days, which matches the source for this season.
- The answer prompt now carries today's date, so the model can tell the seasons
  apart. The acceptance check still expects 355, as written; decide whether ₹365
  (2026-27) is also acceptable.

### Q6 retrieval varies between runs
- "ಸರಿಯಾದ variety ಹೇಗೆ ಆರಿಸ್ಕೊಳಿ" retrieved the cultivation overview in two runs
  and the seed-selection document (sugarcane/03) in a third
  (test_runs/part2_questions.json). The Groq query rewrite is not word-for-word
  repeatable, so the merged ranking shifts. The seed-selection document is a
  reasonable source for choosing a variety, but it is not the one the
  acceptance note names.

### Test machine sleeps / loses network during long runs
- Part 2 run 2: DNS failures ("getaddrinfo failed") for Sarvam and Groq; the
  server returned an honest 503 and saved nothing
  (test_runs/part2_server_run2.log).
- Part 2 run 3: one request measured 5418 s on the client clock and one Groq
  call took 293 s, consistent with the PC sleeping mid-test. Wall-clock times
  that cross a sleep are not meaningful; server-log timings are.

### Real MaleCNS graph runs, but does not yet separate normal from abnormal (superseded)
- Superseded by the flybrain-real pass: with settings chosen on public
  validation data the real graph separates injected anomalies (AUROC 0.754-0.855,
  docs/FLYBRAIN_RESULTS.md) and is now Gage's live graph; it still does not beat
  a z-score. The notes below are the earlier state.
- Built without the 13 GB synapse-point table (flycns only uses that table for
  synapse-centroid positions of neurons without a soma location; the
  neuron-to-neuron graph needs annotations, transmitters and weights):
  166,700 neurons, 25,582,938 connections, compiled in 51 s
  (test_runs/part5_compile.log).
- Time per reading (1500 steps): 10.3-10.6 s on the CPU (NumPy engine), 4.3-4.4 s
  on the RTX 3050 with flycns's torch engine (test_runs/part5_timing.txt).
- Scores on farm 1 (test_runs/part5_flybrain_real.txt): threshold 192,919 (p99 of
  60 held-out clean normal readings); reading 299 (normal) 36,511; reading 534
  (30.5 C, 88 %, soil 16 %) 185,454 -> NOT flagged. The synthetic graph flags 534.
- Likely cause: the score is the RMS z-score over all neurons with a 1e-6 floor
  on each neuron's baseline spread; on the real graph most neurons are almost
  silent, so near-zero spreads produce huge, noisy z-scores. A fix to try: score
  only neurons that fire in the baseline, or floor the spread (e.g. 0.1 Hz) —
  a method change, so it needs re-evaluation with scripts/eval_flybrain.py.
- FLYBRAIN_GRAPH stays "synthetic". To use the real graph anyway:
  FLYBRAIN_GRAPH=malecns (FLYBRAIN_ENGINE=auto picks the GPU when CUDA exists).
- The synapse-point table is still incomplete (93.7 MB of 13.06 GB). It is not
  needed for the graph. To finish it on a faster connection (resumes in place):
  curl -C - -L -o "models/malecns/raw/syn-points-male-cns-v1.0-minconf-0.5.feather" https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/syn-points-male-cns-v1.0-minconf-0.5.feather
  The loader (backend/ai/flybrain.load_real_malecns) currently always compiles
  without it; using it would mean passing synapse_centroids_for_missing=True and
  deleting models/malecns/compiled. Positions do not change the connections.

### One stored AI summary still describes the removed photo analysis
- The real database (storage/observations.db) has 1 observation whose
  `ai_summary` says "The image analysis indicates the crop appears severely dried
  (100 % confidence)" — written before the vision feature was removed. It is the
  newest stored summary, so the dashboard's "Today's report" shows it until a new
  summary is generated (on the next alert, or within SUMMARY_INTERVAL_MINUTES of
  new sensor data). Not changed here (data). To clear it, back up the database,
  then run:
  sqlite3 storage/observations.db "UPDATE observations SET ai_summary = NULL WHERE ai_summary LIKE '%image analysis%';"
  (test_runs/part7_summary_endpoint.txt)

### Final acceptance test (Part 8) failed its pass bar twice
Both runs: scripts/acceptance.py, 10 questions 30 s apart, Groq server on a copy
of the real database.

| Criterion | Attempt 1 | Attempt 2 |
|---|---|---|
| Right document, 10 of 10 | 7 (Q6 wrong doc; Q8, Q9 HTTP 503) | 7 (Q1, Q2, Q8 HTTP 503) |
| No uncaveated invented number | met | met |
| Q9 answered, not refused | not met (HTTP 503) | met |
| Grounding check on >= 8 of 10 | met (8) | not met (7; the 3 errors had no answer to check) |
| Sensor upload p95 < 150 ms | not met (344 ms; p50 78.5) | not met (318.6 ms; p50 78.8) |

- Every HTTP 503 was "Groq request failed: APIConnectionError: Connection error"
  or "APITimeoutError": this machine's connection to api.groq.com dropped
  (3 times in attempt 2). The server failed honestly and saved nothing. Every
  question that got through was answered with the right document in attempt 2.
- Q6 retrieved the seed-selection document in attempt 1; after hybrid
  retrieval (keyword bonus) it retrieved the cultivation overview first in
  attempt 2.
- Upload latency: p95 is the single slowest of 17-19 uploads. In both attempts
  the first upload started FlyBrain's daily baseline fit. Measured without the
  fit running, p95 was 99-108 ms (test_runs/part8_latency_diag.txt). Moving the
  simulation into a worker process did not remove the outlier, so its cause is
  not proven (candidates: the worker process start-up and the fit competing for
  this 4-core laptop's CPU). To check: run the latency test with the baseline
  already fitted, or start the worker at server start-up.
- Q8 expects ₹355 (2025-26); see "Q8 acceptance note conflicts with today's
  date" above.
- Evidence: test_runs/part8_attempt1_*, test_runs/part8_acceptance.*,
  test_runs/part8_server.log.
- Revised Part 8 (after the per-request engine switch, 5 October 13:30-14:00):
  the Groq run met every criterion (10/10 documents, 0 uncaveated numbers, Q9
  answered, 10/10 grounding checks, upload p95 55.1 ms). The 318-344 ms upload
  outlier did not recur, but its cause is still not proven.
