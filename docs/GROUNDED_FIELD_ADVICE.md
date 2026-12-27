# Grounded field status and AI advice

- `/chat` and `/voice/ask` share the orchestrator. Recognized current soil, air
  temperature, humidity, irrigation, field-health and disease questions are
  answered by local rules before model loading or retrieval. English and Kannada
  are supported, including common romanised Kannada questions.
- The newest known-time raw reading for each node is considered independently.
  Explicit unknown-clock backlog is excluded; old readings, offline nodes,
  missing/invalid values, and conflicting thresholds cannot determine a single
  farm-wide status. Freshness uses `SENSOR_FRESH_SECONDS` (or legacy offline
  interval). A future capture never counts as current. New device-timed 0% is a
  valid dry reading; legacy 0% is ambiguous and is never called dry.
- Soil thresholds are the actual configured alert boundaries. They are sensor
  alert rules, not agronomically validated crop-stage thresholds. The advice asks
  the farmer to verify soil and growth stage before deciding irrigation amount.
  The node cannot measure soil temperature, and Gage does not analyse photos;
  disease/pest questions abstain from diagnosis and ask for expert inspection.
- General agronomy still uses RAG and the selected provider; it receives no live
  farm data or previous generated answers. Locally flagged claims, unsupported
  or contradicted verdicts, failed/skipped/malformed/empty verification, and
  assertions of the actual current field condition are withheld. The safe final
  response alone is persisted and sent to the farmer; unverified raw generation
  stays in internal traces (not the public chat response or voice synthesis).
- Classification is a conservative keyword-based router and not a multilingual
  clinical/agronomic classifier. No claim is made that generic LLMs or an LLM
  verifier are infallible. Physical probe calibration, agronomist assessment and
  live multilingual STT/TTS still require field testing. General questions whose
  reference validation is unavailable will receive an honest fallback rather
  than an apparently authoritative answer.

`python -m pytest tests/test_grounded_field_advice.py -q` uses the actual FastAPI
chat handler and disposable SQLite database; model/retrieval calls are mocked.
