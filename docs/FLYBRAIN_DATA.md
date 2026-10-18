# FlyBrain evaluation data

Public datasets used to evaluate FlyBrain on the real MaleCNS graph. Files are
under `data/public/` (not committed). Every number here is from
`test_runs/flybrain/part2_data.json` (`python scripts/flybrain/part2_data.py`).
Loading, cleaning, splitting and anomaly injection are in
`scripts/flybrain/fbdata.py`.

Gage's three channels are temperature, humidity and soil moisture.

## Cleaning rules (same code for every dataset, applied in this order)

- **R1** rows from a device named as a test device are dropped (radish `sensor-test`).
- **R2** rows the source marks invalid are dropped (radish `is_valid = FALSE`).
- **R3** impossible values are dropped: temperature outside −20…60 °C, humidity or
  soil moisture outside 0…100 %.
- **R4** soil moisture exactly 0 is dropped (a disconnected capacitive probe; the
  live Gage service does not score soil-0 readings either).
- **R5** repeated timestamps: the first row is kept.

## Splits (time order, never random)

First 50 % of the clean rows: **baseline** (normal behaviour; labelled event rows
are left out of the fit). Next 20 %: **validation** (all settings are chosen
here). Last 30 %: **test** (used once, with the chosen settings).

---

## a. Radish microgreens (primary)

- **Source:** Mendeley Data, "Dataset of Radish Microgreens", doi
  10.17632/3cppktpvwj.1, https://data.mendeley.com/datasets/3cppktpvwj
  (Binus University, Indonesia).
- **Licence:** CC BY 4.0.
- **Hardware:** ESP32, DHT22, capacitive soil moisture sensor v1.2 (the same
  kind of hardware as a Gage node).
- **Files:** "Raw Dataset of Radish Microgreens.csv" (SHA-256 c2230470…) and
  "Radish Microgreens Training Dataset.csv" (eb2f9194…), both matching the
  hashes Mendeley publishes. The description mentions four files; the two
  evaluation files are not in the public file list. They are not needed here:
  the raw file holds the whole series, and this evaluation makes its own time
  split and its own injected anomalies.
- **Raw:** 33,852 rows; columns id, device_id, device_timestamp, soil_moisture,
  temperature, humidity, battery_level, received_at, is_valid, row_num,
  total_rows; 2026-04-21 14:07 to 2026-05-29 13:06 (server clock, `received_at`;
  `device_timestamp` has 1970 values after resets); median interval 65.2 s; 36
  gaps over 1 hour; no missing values.
- **Devices:** DVC-E08CFE365C50 21,367 rows, DVC-F42DC96D7544 12,470,
  sensor-test 15. **Only DVC-E08CFE365C50 is used** (the longest series, one
  field = one Gage farm).
- **Channels:** temperature → temperature, humidity → humidity, soil_moisture →
  soil moisture. All three present.
- **Cleaning:** R1 dropped 15, R2 dropped 28 (all devices), leaving 21,365 rows for
  DVC-E08CFE365C50; R3 0; R4 6 (4 runs of zeros, longest 3); R5 0.
  **21,365 → 21,359 rows**, 2026-04-21 14:08 to 2026-05-21 04:56, median interval
  65.5 s.
- **Clean values:** temperature 23.2–33.0 °C, humidity 59.2–99.9 %, soil
  moisture 4.0–100.0 %.
- **Splits:** baseline 10,679 rows (to 2026-05-12 00:14), validation 4,272 (to
  2026-05-15 15:56), test 6,408 (to 2026-05-21 04:56).
- **Labels:** none for the raw series. Anomalies are injected (see below).

## b. Summer jute, Bangladesh (real field data)

- **Source:** Mendeley Data, "Summer Jute Environmental Sensor Dataset from
  Bangladesh", doi 10.17632/d6xfg44r6m.3,
  https://data.mendeley.com/datasets/d6xfg44r6m (Sher-e-Bangla Agricultural
  University field).
- **Licence:** CC BY 4.0.
- **Hardware:** ESP32-S3, DHT22, capacitive soil moisture sensor, rain sensor.
- **File:** "Summer Jute Environmental Sensor Dataset from Bangladesh.csv"
  (SHA-256 1d185c41…, matches Mendeley's).
- **Raw:** 5,235 rows; columns DateTime, Location, Season, Temperature,
  Humidity, Rainfall, Soil_moisture, Type, Sowing, Growth, Harvest;
  2026-03-15 12:00:00 to 2026-04-12 14:54:20; median interval 10 s; 4 gaps over
  1 hour (the data are short recording sessions, not a continuous series); no
  missing values. The authors say the file was already cleaned.
- **Channels:** Temperature, Humidity, Soil_moisture → Gage's three. Rainfall
  (0/1) is not used.
- **Cleaning:** R3 0, R4 0, R5 0. **5,235 → 5,235 rows.**
- **Clean values:** temperature 15.48–47.5 °C, humidity 40.0–92.32 %, soil
  moisture 4.0–86.09 %.
- **Splits:** baseline 2,617 rows (to 2026-03-29 13:27:00), validation 1,047 (to
  2026-04-05 13:27:00), test 1,571 (to 2026-04-12 14:54:20).
- **Labels:** none. Anomalies are injected.

## c. Grapevine with mildew labels

- **Source:** Zenodo record 14989522, "AgriDataValue - Environmental Data for
  Powdery Mildew, Downy Mildew", doi 10.5281/zenodo.14989522.
- **Licence:** CC BY 4.0.
- **File:** environmental_data.zip (MD5 806db5d1…, matches Zenodo's). Only the
  five `*_original_*` files (2020, 2021, 2022, 2023, 2024_1) are used; the
  `synth` and `noised` files are synthetic and are not used.
- **Raw:** 1,511 rows (one per day), tab-separated; columns date, air_hum,
  air_hum_min, air_hum_max, air_temp, air_temp_min, air_temp_max, pluvm,
  down_mildew, powdery_mildew, botrytis, erysiphe; 2020-02-26 to 2024-04-28;
  median interval 1 day; no missing values.
- **Channels:** air_temp (daily mean) → temperature, air_hum (daily mean) →
  humidity. **No soil moisture**: only two channels are used, and the
  "impossible combination" anomaly (it needs soil moisture) is skipped for this
  dataset.
- **Labels:** down_mildew 204 days, powdery_mildew 209, botrytis 20, erysiphe 5.
  A day is a **real event** when down_mildew or powdery_mildew is 1: 214 days.
  These are disease labels, not sensor faults; the weather on those days is a
  risk pattern, so this tests something different from the injected faults.
- **Cleaning:** R3 0, R5 0. **1,511 → 1,511 rows.**
- **Clean values:** temperature −0.971–31.857 °C, humidity 31.256–98.209 %.
- **Splits:** baseline 755 days (to 2022-03-28, 99 event days, left out of the
  fit), validation 302 (to 2023-01-25, 40 event days), test 454 (to 2024-04-28,
  75 event days).

## d. ERA5-Land, three Karnataka sugarcane areas (sugarcane region dataset)

**This is model reanalysis data, not a field sensor.** ERA5-Land is computed by
the ECMWF land-surface model driven by ERA5 atmospheric reanalysis, on a grid of
about 9 km. Each series is the model's estimate for the grid cell around a point,
not something a probe in a field measured.

- **Source:** Copernicus Climate Data Store, dataset
  `reanalysis-era5-land-timeseries`, doi 10.24381/ee82e357.
- **Licence:** CC-BY (Copernicus licence; cite the dataset and Copernicus).
- **Points:** Mandya 12.52 N 76.90 E, Belagavi 15.85 N 74.50 E, Mudhol 16.33 N
  75.28 E. Period requested 2015-01-01 to 2025-12-31, hourly (UTC).
- **Variables:** 2 m temperature (K), 2 m dewpoint temperature (K), volumetric
  soil water layer 1 (0-7 cm, m³/m³).
- **Conversions:** done in the supplied file (its data card): temperature
  °C = K − 273.15; relative humidity from temperature and dewpoint with the
  Magnus formula, capped at 100; soil water % = m³/m³ × 100. `fbdata.load_era5`
  reads it as is; it can also convert a raw CDS download the same way.
- **Not the same quantity as Gage's soil channel:** ERA5 gives volumetric water
  content of the top 7 cm of a model grid cell; a Gage node's capacitive probe
  gives a percentage calibrated by its firmware. Their scales are not
  interchangeable, which matters when this data is the reference baseline for a
  real farm (readings are normalised against the reference's range).
- **Channels:** temperature, relative humidity, soil moisture: all three.
- **Cleaning:** the same rules R3 and R5 (R4 cannot apply: model soil water is
  never exactly 0). Each site is its own series with its own time split.
  Drift and stuck-sensor windows W = 24 readings (one day).
- **File used:** `data/public/era5_land/era5_land_karnataka.csv`, supplied
  already converted (nothing downloaded here; gitignored), with its own data
  card `era5_land_karnataka_DATA_CARD.md`. Columns timestamp_utc, place,
  grid_lat, grid_lon, temperature_c, humidity_pct (Magnus formula, capped at
  100), soil_moisture_pct, soil_temperature_c, dewpoint_c. No rainfall. Soil
  temperature and dewpoint are not used.
- **Grid points actually used** (from the file): Mandya 12.5 N 76.9 E, Belagavi
  15.8 N 74.5 E, Mudhol 16.3 N 75.3 E.
- **Per place** (`test_runs/flybrain/part2_era5.json`, `scripts/flybrain/part2_era5.py`):
  96,432 rows, 2015-01-01 00:00 to 2025-12-31 23:00 UTC, interval 1 hour, no gaps
  over 1 hour, no missing values. Cleaning R3 0, R4 0, R5 0: **96,432 → 96,432**.
- **Clean value ranges:** temperature Mandya 11.27-38.87, Belagavi 11.58-38.52,
  Mudhol 11.71-41.59 °C; humidity 7.4-99.8, 10.8-100.0, 5.5-99.7 %; soil water
  11.91-43.0, 14.87-45.1, 25.11-52.0 %.
- **Splits per place:** baseline 48,216 rows (to 2020-07-01 23:00), validation
  19,286 (to 2022-09-13 13:00), test 28,930 (to 2025-12-31 23:00).
- **Use in Gage:** the default reference baseline pools the three places'
  baseline slices (normalisation range) and validation slices (threshold).

---

## Injected anomalies (validation and test slices)

Made from copies of event-free readings of the same slice
(`fbdata.inject`). Sizes are relative to the baseline slice's standard
deviation (SD) of the channel. The channel and the sign are random.

- **Spike:** one channel moved by 6 SD in a single reading.
- **Slow drift:** one channel offset by 4 SD × (j+1)/W, where j is the reading's
  position in a W-reading linear ramp. Early points of a drift are small by
  design, so no single-reading detector can catch all of them.
- **Stuck sensor:** one channel holds the value it had W/2 to 2W readings
  earlier. If the field barely changed, the stuck value equals the true one and
  the reading cannot be told apart.
- **Impossible combination:** soil moisture at the baseline 99th percentile
  (very wet) with humidity 5 % (near zero). Radish and jute only.
- **W** (readings): radish 60 (about 1 hour), jute 360 (about 1 hour), grapevine
  7 (1 week).
- Values are clipped to the physical limits in R3.
