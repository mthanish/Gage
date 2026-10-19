# Known limitations

What Gage does not do well yet, stated plainly. Evidence files are in
`test_runs/`; open work is in [OPEN_ITEMS.md](OPEN_ITEMS.md).

## The fine-tuned model (v9) is now the default

- `models/sarvam_agri_v9` is a LoRA adapter on Sarvam-1, trained on a **clean
  train/val split** where no record appears in both training and validation.
  It replaces `models/sarvam_agri_final` (whose validation set may have
  contained copies of training records, making its reported loss optimistic).
- v9 runs on the local GPU (RTX 3050, 4-bit NF4, bf16 compute) at about
  0.15 s per token. Cold-start load time: ~17 s on this machine.
- On the ten acceptance questions (14 October 2026, `test_runs/v9_acceptance.txt`)
  v9 got **5 of 10 key facts** — the same score as the previous adapter.
  0 uncaveated invented numbers. Mean answer time 17.1 s (max 32.9 s).
- The model frequently does not use the retrieved text. Failures: Q2 (no
  mention of iron), Q5 (no date or city), Q7 (no depth: gives general advice),
  Q8 (does not cite the FRP figure), Q10 (talks about rainfall instead of the
  soil reading from sensors).
- Groq (`openai/gpt-oss-120b`) is still selectable per request and scores
  higher on key facts (9/10). The fine-tuned engine is the live default; both
  can be chosen via `"provider"` in the chat API or the dashboard dropdown.
- **Loading on Windows with CUDA 13 + safetensors 0.7**: the default mmap path
  causes a segfault or Win32 error 1455. `sarvam_llm.py` patches `safe_open`
  with a plain file-IO reader for the duration of the base-model load.

## FlyBrain

- With `FLYBRAIN_GRAPH=malecns` FlyBrain scores readings on the **real MaleCNS
  v1.0 graph** (mapping B: the fly's thermo- and hygrosensory neurons), as
  named by `GET /farm/{id}/anomaly` and on the dashboard. Results:
  [FLYBRAIN_RESULTS.md](FLYBRAIN_RESULTS.md).
- **It does not beat simple baselines.** On three public datasets a per-channel
  z-score matched or beat every graph method (AUROC radish 0.858, jute 0.803,
  grapevine 0.800). The real graph beat a random graph (Wilcoxon p = 0.0026) but
  not a rewired graph with the same links per neuron (p = 0.136).
- No method catches a stuck sensor from single readings, and none separates
  real grapevine mildew days well.
- Until a farm has 2000 clean readings over 14 days, FlyBrain compares it with
  the Karnataka ERA5-Land reference baseline: model reanalysis, not field
  sensors, and its soil water is not on a capacitive probe's scale. Real probe
  readings from the bench test scored above its threshold 52.02 % of the time
  (test_runs/flybrain/part8_reference_check.json), so on a reference baseline the
  score is information only and raises no alert.
- The stuck-sensor check (status only) flags a value unchanged for 1 hour
  (temperature), 30 minutes (humidity) or 12 hours (soil moisture). A stuck soil
  probe therefore takes 12 hours to show, and a disconnected probe reading 0 is
  left to the soil-low alert (test_runs/flybrain/part9_stuck_durations.json).
- Each score costs about 0.36 s of GPU time (RTX 3050).
- The earlier evaluation on farm 1 (AUROC 0.995-0.998, test_runs/part4_eval*)
  used the synthetic graph and bench-test readings; it is superseded.
- Mapping soil moisture, temperature and humidity onto fly neurons is a design
  choice, not a biologically validated encoding. A score is a statistical flag
  relative to this farm's own history, not a diagnosis.

## Sensor history has gaps

- 366 of 549 readings on the demo farm have soil moisture exactly 0 in long
  runs: the probe was almost certainly disconnected. FlyBrain leaves those rows
  out (183 clean rows remain) and does not score a soil-0 reading.
- The soil alert rule still fires on a 0 reading ("Low soil moisture 0%"); the
  alert rules were not changed.
- The node was also offline for long stretches, so recent readings can be days old.

## Fact checking under rate limits

- The Groq account allows 8,000 tokens per minute per model. The Groq grounding
  check is skipped when the token budget is nearly used (for example, three
  questions at once). Then only the local number and name checks run, and the
  answer says so.
- The local checks only catch numbers with units, named inputs, judgements on
  readings and titled person names. Other kinds of invented claims are caught
  only by the Groq check.
- The Groq check sometimes lists generic advice (for example "observe the
  crop") as "not in Gage's sources", so caveats can be longer than needed, and
  the farmer's soft fact-check note can appear on an answer that is fine.

## Answers and retrieval

- Retrieval of mixed Kannada/English questions depends on the Groq rewrite,
  which is not word-for-word repeatable; the chosen document can change between
  runs (Q6 in test_runs/part2_questions*).
- "This season" depends on today's date, which is in the prompt; the FRP for
  2025-26 (₹355) and 2026-27 (₹365) are both in the knowledge base.
- Spoken answers can be long (one Kannada answer was 2.8 minutes of audio).
- Gage needs internet for answers (Groq) and voice (Sarvam). There is no
  offline answerer.
- Gage does not analyse photos.
