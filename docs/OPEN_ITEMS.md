# Open items

Things that are not finished, or that need someone with access, a decision or
hardware. Each says what was seen and where the evidence is.

## Fine-tuned model v10 (branch v10-model, 18 October 2026)

### Gage now runs v10; v10 vs v9 on the 10-question acceptance test
- .env: SARVAM_ADAPTER_PATH=./models/sarvam_agri_v10, SARVAM_PROMPT_FORMAT=v10 (since
  18 October). Back to v9: ./models/sarvam_agri_v9 and SARVAM_PROMPT_FORMAT=v9.
  v10's prompt is its plain-text training format (stricter system line, up to 3
  numbered titled chunks, 200 new tokens, no repetition penalty); no chat template.
- **Refusal retry (v10 only, backend/ai/orchestrator.py):** when v10 refuses
  (backend/ai/refusal.py), it is asked once more with the chunks found by the other
  query rewrite (Sarvam if the first context came mostly from Groq's, and the reverse).
  Its answer is kept only if it does not refuse too; otherwise the first refusal
  stays. Every retry is logged ("v10 refusal retry") and returned as `retry` in the
  chat response. Tests: tests/test_v10_retry.py.
- **Units and numbers kept through query rewriting (backend/ai/query_units.py):** any
  number, range or unit (cm, mm, kg, ha, ppm, t/ha, %, percent) of the question that a
  rewrite lost is added back verbatim; Groq's rewrite prompt also asks to keep them.
  Tests: tests/test_query_units.py (the 7-8 cm question; live check with GAGE_LIVE=1:
  Sarvam and Groq kept "7-8 cm" for both the Kanglish and the Kannada question).
- Results, 18 October, same script, copies of the real database, query rewriting
  working (test_runs/v10_acceptance.*, test_runs/v9_rerun_acceptance.*):

  | | v10 (retry + units) | v9 (units) |
  |---|---|---|
  | key facts | 7/10 | 6/10 |
  | passed | Q1 Q2 Q3 Q4 Q6 Q7 Q9 | Q1 Q2 Q3 Q4 Q6 Q9 |
  | refusals | 1: Q6 (retried, refused again, kept) | 0 |
  | retries | Q3 answered on retry (7-8 cm), Q6 refused again | - |
  | invented numbers without caveat | 0 | 0 |

- Earlier runs kept for comparison: *_oct18a (no query rewriting, Sarvam out of credits:
  v10 5/10, v9 5/10), *_oct18b (rewriting on, no retry: v10 6/10 with Q3 and Q6
  refused, v9 5/10), v10_acceptance_oct18c (retry on but Q3's new refusal wording,
  "... bagge maahiti illa", was not yet recognised, so Q3 was not retried: v10 6/10).
- Still failing on both: Q5 (no 8 June or Bengaluru), Q8 (v10: no Rs 355; v9: no 14 days),
  Q10 (neither quotes the soil reading nor says what is missing); v9 also Q7.

### v10 now sees the farm's latest sensor reading (Q10)
- Before: no sensor data reached v10 (build_compact sent only knowledge; a 2026-10-04
  test on the older adapter had answered the readings instead of the question).
- Now (v10 format only; v9 unchanged): the latest real ESP32 reading becomes the first
  context chunk, "[1] Your field sensor now": reading time (IST, with its age), soil
  moisture, soil temperature, air temperature, humidity. Skipped when there is no
  reading from the last 6 hours. Only real values: the node has no soil temperature
  probe, so that line says "not measured by this sensor node"; soil moisture exactly 0
  is reported as "not reporting (the probe reads 0 %, likely disconnected)". The
  refusal retry keeps the chunk. Logged per answer ("v10 sensor chunk: included |
  skipped"). Tests: tests/test_sensor_chunk.py.
- Acceptance, 18 October (test_runs/v10_acceptance.*, test_runs/v10_sensor_acceptance.*):
  - copy of the real database as it is (latest reading 6 October, soil 0): chunk
    skipped on all 11 calls; Q10 FAIL; v10 7/10.
  - same copy plus ONE test upload through POST /node/sensors (26.9 C, 68 %, soil 60 %,
    the median of this node's own connected-probe readings; test_runs/v10_sensor_test_reading.txt):
    chunk included on all 11 calls; Q10 PASS (quotes 60 %); v10 9/10 (Q5 also passed:
    "8 June 2025", Bengaluru). No question lost.
- But Q10's reasoning is wrong: "moisture stress ... because the readings show about
  60% moisture level". Gage's dry-soil alert is below 20 %. The fact check caveated both
  claims. The acceptance check only asks that the reading is quoted, so it passes; a
  stricter check (and maybe the dry-soil threshold in the chunk) is still open.
- The chunk changes the context of every question, so wording elsewhere shifts; Q7 began
  "your reading is correct", which makes no sense for that question.
- Q10 in the real deployment needs the ESP32 reporting (it has sent nothing since
  6 October, and its soil probe read 0 then).

### Q10, 19 October: Gage's own status line, field questions only, stricter check
- The sensor chunk now carries one status line per value, computed by Gage from its alert
  thresholds (config soil_moisture_min 20, temperature_max 40, humidity_max 85), e.g.
  "Soil moisture status: normal. Gage's own rule marks soil below 20 % as dry." No line for
  a missing value or a soil 0 (disconnected probe).
- The chunk goes only to questions about the farmer's own field or conditions now:
  question_type() == "farm" (my, now, today, nanna, iga, ...) or a short list (soil,
  moisture, field, mannu, gadde, tevamsha, onagide, ಮಣ್ಣು, ತೇವಾಂಶ, "should I irrigate",
  "irrigation madbeka", "neeru haakbeka", "ನೀರು ಹಾಕಬೇಕಾ", ...). In the 10 questions only Q9 and
  Q10 get it; Q7 does not. The dashboard chips about watering and soil do.
- The Q10 check now reads the model's own words: with a real reading it must quote it and,
  at or above 20 %, must not call the soil dry, stressed or below the threshold (tests:
  tests/test_acceptance_q10.py). Its first version missed "well below the minimum 20 percent
  threshold"; that wording is now caught (run kept as v10_sensor_oct19a_*).
- Acceptance with one test upload (26.9 C, 68 %, soil 60 %), copy of the real database
  (test_runs/v10_sensor_acceptance.*): v10 7/10. Q10 FAIL: "your current soil moisture
  condition is very dry -- well below 20 percent", although its context said
  "Soil moisture: 60 %" and "status: normal". v10 does not follow Gage's status line;
  the stricter check now reports it. Gage's fact check caveated the claim.
- Open: v10 misreads soil numbers; options are answering Q10-type questions from Gage's own
  status line (no model), or more fine-tuning data with sensor chunks.

### Test data written into the real database (found and removed, 18 October)
- tests/test_flybrain_real.py redirected DATABASE_URL at its own import; in a full
  `pytest tests` run another module had already imported the backend, so two FlyBrain
  tests wrote into storage/observations.db: farmer 3 (7777777777), farm 3, node
  own-node with 2,101 readings, 2 fake farm-1 readings (ids 635-636, timestamped in
  local time so they looked like future readings), and 3 FlyBrain scores. No alerts.
- Removed exactly those 2,109 rows after a full backup
  (storage/observations.db.bak-2026-10-18-before-test-cleanup, gitignored); the database
  is back to 634 readings, latest 6 October, integrity ok.
- Fixed: tests/conftest.py points the whole session at a temporary database before any
  test module loads and fails every test if the backend is connected to the real one; the
  FlyBrain tests stamp readings in UTC. A full run afterwards (68 passed) left the real
  database's row counts and modification time unchanged.
- The two acceptance runs made on a copy of the polluted database are kept as
  *_polluted (not valid results).

### Services, 18 October (test_runs/services_check.json)
- Sarvam: key works (one call first: /transliterate "neeru" -> "ನೀರು"); query rewrite
  for Kannada and Kanglish and speech (text-to-speech, then speech-to-text recovered
  the sentence exactly) all work. Groq rewrite works.
- Avast still re-signs HTTPS (both APIs present "Avast Web/Mail Shield Root"). Gage's
  server is not affected: backend/main.py makes Python trust the Windows certificate
  store (truststore). Standalone scripts that use certifi alone still fail TLS.
- Sarvam calls per voice question (POST /voice/ask): 1 speech-to-text; 0-2 for the
  query rewrite (0 when the question already matches the knowledge base at
  RETRIEVAL_DIRECT_TRIGGER 0.87, 1 for Kannada script via /translate, 2 for Kanglish
  via /transliterate then /translate); 1 text-to-speech per piece of the spoken
  answer (pieces of at most 480 characters, split on sentences; the soft
  fact-check note is spoken too, the QA caveat never). A Kanglish question with a
  short v10 answer: 4 calls.

## Fact-check display and crop-status false refusals (2026-10-19)

- The QA caveat ("Please double-check before acting: ...") is no longer in the
  farmer's answer (chat, voice, spoken audio, photo summaries, chat memory). The
  farmer gets the model's answer and, if anything was flagged, one soft line
  (`fact_check_note`) shown under it with a ⚠ icon. The full caveat is `qa_review`
  in the answer-trace log. `unsupported_claims` is still in the /chat JSON for
  scripts/acceptance.py; the UI does not show it. There is no admin panel yet.
- "Nanna crop hegide?", "Yavudadru disease ide na?", "ನನ್ನ ಬೆಳೆ ಹೇಗಿದೆ?" were
  refused: Groq rewrote the first to "What crop am I growing?" and Sarvam's literal
  "How is my crop?" ranked the crop *insurance* document first; "Do I have any
  disease?" found nothing above the score floor. Fixed: Sarvam's translation is
  anchored to sugarcane (knowledge.anchor_sugarcane, no network). All three now
  retrieve diseases/01_disease_management.md, with or without Groq.
- ff15728 also added crop-status rules to the Groq rewrite prompt. That broke
  "Naanu irrigation madbeka?": Groq padded it into "sugarcane irrigation requirement
  for current growth stage and rainfall conditions", the Key Facts chunk ("Recommended
  irrigation depth per application: 7-8 cm") dropped out of v10's three, and v10 said
  "sigida maahiti nalli idakke uttara illa" (retry refused too). The Groq prompt is
  back to its pre-ff15728 text; the anchor alone keeps the crop-status fix.
  Evidence: test_runs/irrigation_madbeka_debug.json (full v10 prompts and outputs,
  before / after), test_runs/retrieval_regression.json (scripts/retrieval_regression.py:
  ten acceptance questions + the four above + insurance, no Sarvam calls; no
  regressions, Q2 now gets three iron-chlorosis chunks instead of two).
- v10 is sensitive to which three chunks it gets: Q3 refused with this same sentence
  on 2026-10-18 (v10_acceptance_oct18a/b) with four irrigation chunks scoring 0.90+.
  "Naanu irrigation madbeka?" is now acceptance Q11: irrigation document, must give
  the 7-8 cm depth, must not refuse (bar item q11_7_8_cm_not_refused). Not yet run
  against the live server.
- Open: with no fresh sensor reading and no photo, v10 answers "how is my crop" by
  inventing a diagnosis ("the photo shows chlorosis", "this is red rot"). The fact
  check flags it and the farmer sees the soft note, but the answer is still wrong.
  Gage cannot see the crop; this question needs a fresh reading or a fixed reply
  ("I can't see your crop; check for these symptoms").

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

### ERA5-Land data and the Karnataka reference baseline (resolved)
- The data arrived already converted, as one gitignored file:
  data/public/era5_land/era5_land_karnataka.csv (+ _DATA_CARD.md): Mandya,
  Belagavi, Mudhol, hourly 2015-2025, 96,432 hours each. No CDS key was used.
  `python scripts/flybrain/part2_era5.py` cleaned it: nothing dropped
  (test_runs/flybrain/part2_era5.json).
- The earlier end-to-end check stopped with "CUDA error: out of memory": the GPU was
  held by FlyBrain worker processes that earlier test servers had left behind. Those
  were stopped; `anomaly.shutdown()` now ends its worker process and the tests stop
  the whole server process tree.
- The Karnataka reference is now fitted and is the default (threshold 0.2432). Tests
  with it (test_runs/flybrain/part6_tests.json): a median reference reading scored
  0.1816 (not flagged), a 6-SD temperature spike 0.2739 (flagged, no alert: see
  below); uploads during a full fit and scoring 368, all HTTP 200, p95 70.3 ms.

### FlyBrain alerts only on the farm's own baseline (resolved)
- 173 real probe readings from the bench test scored above the Karnataka threshold
  90 times (52.02 %), above the radish threshold 64 times (36.99 %)
  (test_runs/flybrain/part8_reference_check.json). ERA5-Land is smooth model data on a
  ~9 km grid and its soil water is not a capacitive probe's percentage.
- So on any reference baseline the FlyBrain score is shown as information only and
  raises no alert; alerts turn on when the farm has its own baseline (2000 clean
  readings over 14 days) and the radish-test AUROC bar is met. The dashboard card
  says "Information only - no alerts", why, and the progress to the farm's own
  baseline. Tested: reference baseline, spike flagged, 0 alerts; own baseline of
  2100 readings over 14.6 days, spike flagged, 1 alert (part6_tests.json).
- Watch: in that own-baseline test the spike was only just above the threshold
  (0.8647 vs 0.863). A real farm's own baseline will set its own threshold; check
  the first weeks of alerts.

### Stuck-sensor rule: time windows per channel (resolved)
- The first rule (12 identical readings in a row) flagged 51.4 % of the node's soil
  readings and 65.5 % of radish soil readings (test_runs/flybrain/part8_stuck_rule.json):
  slow, whole-percent soil values legitimately repeat.
- Measured instead how long normal readings stay unchanged, in hours
  (scripts/flybrain/part9_stuck_durations.py, test_runs/flybrain/part9_stuck_durations.json;
  a reporting gap over 60 minutes starts a new run). Radish run lengths, p99 / max:
  temperature 0.43 / 1.68 h, humidity 0.07 / 0.4 h, soil moisture 3.52 / 11.55 h.
- Chosen windows (the shortest of 0.5, 1, 2, 3, 4, 6, 8, 12 ... h under 2 % on both radish
  and the node): **temperature 1 h, humidity 30 min, soil moisture 12 h**. Flag rates:
  radish 0.398 % / 0 % / 0 %; Gage node 0 % / 0 % / 0 %; jute and grapevine 0 %;
  ERA5-Land (not a sensor; the rule isn't applied to it) soil 3.0-12.0 %, humidity
  1.3-2.2 %. Still status only, no alerts (backend/services/stuck_sensor.py).
- Limits: the node data constrains little: after leaving out 451 disconnected-probe
  readings (soil exactly 0), its sessions are short and no value stayed unchanged
  longer than 0.1 h. Those soil-0 readings stayed unchanged for at most 3.2 h, under the
  12 h window, so the rule does not catch a disconnected probe; the soil-low alert and
  FlyBrain's cleaning already treat soil 0 as a fault. A stuck soil probe takes 12 hours
  to show.

### Sugarcane region (ERA5-Land) Part 5 evaluation not run
- Deliberately not run. Estimate, not measured: about 840 simulated readings per site x 16
  graph runs x 0.36 s on the RTX 3050, about 1.3 GPU hours per site, about 4 for all three. `python scripts/flybrain/part5_eval.py`
  adds the three places with the Part 4 settings, nothing tuned on them; cached results
  for the other datasets are reused. No ERA5 anomaly-detection results exist yet.

### Set FLYBRAIN_EXCLUDE_BEFORE when the node goes into a field
- The ESP32 node has never been installed in a real field (confirmed 16 October
  2026): every reading before 2026-10-01 is bench test data, and
  FLYBRAIN_EXCLUDE_BEFORE=2026-10-01 keeps it out of any farm baseline.
- When the node is installed, set FLYBRAIN_EXCLUDE_BEFORE to the installation
  date so the readings from October's tests are left out too. Until the farm
  has 2000 clean readings over 14 days, FlyBrain uses the Karnataka ERA5-Land
  reference baseline, information only, no alerts.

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
