# Sensor capture integrity and offline recovery (firmware 1.3.0)

Update the backend first, then flash `firmware/esp32_node.ino`. Existing firmware
and clients can still POST the old numeric fields to `/node/sensors`. The database
startup path adds nullable metadata columns and a unique `(node_id, reading_id)`
index; it does not drop old rows. Back up an existing deployment database before
upgrading and use a formal migration process in production.

## New capture protocol

- The device generates a 128-bit random, hexadecimal `reading_id` for each
  measurement and never changes its ID, timestamp or payload on retry.
- An authenticated `GET /node/time` returns server Unix time (plain-text seconds).
  The firmware synchronizes its local clock on Wi-Fi connection and periodically
  afterward; a disconnected device preserves time while powered.
- `timestamp` is an ISO-8601 capture timestamp. The API converts offsets to UTC
  (legacy zone-less timestamps mean UTC), allows only 30 seconds of forward
  clock skew, and stores `received_at` separately.
- `timestamp_quality` is `device` for known capture UTC, `unknown` when the
  device clock was unavailable, and `received` for legacy requests without a
  timestamp or reading ID. Unknown captures are retained in history with a
  receipt-time placeholder and no sensor capture timestamp; they do not produce
  live alerts, AI summaries or anomaly inputs.
- Percentages must be finite and 0–100; DHT22 temperatures must be finite and
  within -40–80°C. Invalid payloads receive HTTP 422. Missing channels are JSON
  null, not zero. Explicit battery null on heartbeat clears the old mock value.
- A repeat ID with identical payload gets the same observation and HTTP 200;
  reuse with different content receives HTTP 409. A deduplicated retry and stale,
  unknown-time or out-of-order capture cannot raise/resolve live sensor alerts.
  Photo/sensor matching compares capture times, not arrival times.

Example:
```json
{"reading_id":"4271a2e803c78dec32fd17ef4b3c516b","timestamp":"2026-12-25T12:15:00Z",
 "timestamp_quality":"device","temperature":25.2,"humidity":61.1,
 "soil_moisture":42.0,"battery":null}
```

A valid calibrated dry sensor can read 0%. The new firmware marks ADC readings
near the rails (≤10, ≥4085) unavailable, because a disconnected or shorted probe
is plausible. This is a heuristic, not proof of electrical health, and not a
substitute for actual probe calibration. Legacy zero is ambiguous and does not
justify a low-soil alert. No battery-sensing circuit exists in this sketch;
battery must stay unknown unless one is added and calibrated.

The farm summary reports a capture timestamp, quality, node ID and sensor status
(`fresh`, `partial`, `stale`, `unavailable`). Default freshness is 180 seconds
(`SENSOR_FRESH_SECONDS`), separate from network contact. A phone image or heartbeat
cannot make stale ESP32 data fresh. Full current health is unknown if any required
channel is missing or stale; dashboard hides stale values, while timelines retain
historical values. Historical/unclocked details do not offer current irrigation
instructions.

## ESP32 durable offline queue

The ESP32 requires a LittleFS-capable filesystem partition and the same DHT,
SSD1306 and GFX libraries as before. The firmware never auto-formats a failed
mount, to avoid erasing prior readings; provision/format an empty partition once
on a new board using the board's filesystem tools before using the sketch.

- On failure/offline, the exact JSON is written to a temporary file, flushed,
  then renamed to a committed record. Reboot scans committed records and
  removes abandoned temporary writes. Capacity is 120 records (about one hour
  at 30 seconds/sample); overflow drops the oldest record explicitly in the
  serial monitor and OLED. Capacity can be tuned to the actual partition.
- Normal successful online uploads bypass flash to reduce erase wear. Failed or
  ambiguously acknowledged uploads enter the durable queue. A sudden power loss
  during a normal in-flight POST before the failure can be queued can still lose
  that one sample. Absolute no-loss capture would require persisting all samples
  before send or nonvolatile hardware designed for sustained writes.
- Replays use the original payload, oldest first at one-second pacing, with a
  10-second retry backoff after failure. Delete only after HTTP 200 or explicit
  permanent HTTP 409/422 rejection (the latter is reported as loss). A dropped
  timeout acknowledgement is safe because the server deduplicates retries.
- If LittleFS fails, eight samples can be held in RAM, which does not survive a
  reboot; flash errors and queue overflow are reported, never silently concealed.
  Captures before the device synchronizes after cold boot remain timestamp-unknown
  permanently unless a real RTC is added.
- The local HTTP configuration remains intentional for the original LAN demo;
  use authenticated HTTPS for real deployments. Hardware wiring, calibration,
  power-cut behavior, flash capacity and long-term wear need a physical-board
  test. This patch's API regressions do not substitute for hardware validation.

## Testing

`python -m pytest tests/test_telemetry_reliability.py` checks the actual FastAPI
routes against throwaway SQLite: invalid/non-finite/future data, UTC conversion,
retry identity/conflict, stale/history semantics, historical alert safety,
missing channels, device UTC endpoint, battery null and real vs ambiguous dry.
No live model/provider or physical device is required for these checks.
