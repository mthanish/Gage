"""v10's "Your field sensor now" chunk (backend/ai/prompt_builder.sensor_chunk / build_compact).

    python -m pytest tests/test_sensor_chunk.py -q
No model, no database: readings are plain objects with the SensorReading fields.
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.ai import orchestrator, prompt_builder, service  # noqa: E402
from backend.ai.knowledge import KnowledgeDoc, Retrieval  # noqa: E402
from backend.ai.prompt_builder import build_compact, sensor_chunk  # noqa: E402

NOW = datetime(2026, 10, 18, 10, 30, tzinfo=timezone.utc)          # 16:00 IST
DOCS = [KnowledgeDoc(title=f"Doc {i}", text=f"Text {i}.", source=f"d{i}.md") for i in (1, 2, 3, 4)]


def reading(minutes_ago=20, soil=42.0, temp=27.5, hum=70.0, naive=True):
    t = NOW - timedelta(minutes=minutes_ago)
    return SimpleNamespace(timestamp=t.replace(tzinfo=None) if naive else t,
                           soil_moisture=soil, temperature=temp, humidity=hum)


def test_fresh_reading_becomes_the_first_chunk():
    chunk = sensor_chunk(reading(), NOW)
    assert chunk == ("Reading time: 2026-10-18 15:40 IST (20 minutes ago)\n"
                     "Soil moisture: 42 %\n"
                     "Soil moisture status: normal. Gage's own rule marks soil below 20 % as dry.\n"
                     "Soil temperature: not measured by this sensor node\n"
                     "Air temperature: 27.5 C\n"
                     "Air temperature status: normal. Gage's own rule marks air above 40 C as heat stress.\n"
                     "Humidity: 70 %\n"
                     "Humidity status: normal. Gage's own rule marks humidity above 85 % as too humid "
                     "(disease risk).")
    ctx, _ = build_compact(DOCS, "Is my soil too dry right now?", "numbered", chunk)
    assert ctx.startswith("[1] Your field sensor now\nReading time: 2026-10-18 15:40 IST")
    assert "\n\n[2] Doc 1\nText 1.\n\n[3] Doc 2\nText 2.\n\n[4] Doc 3\nText 3." in ctx
    assert "Doc 4" not in ctx                        # still at most 3 knowledge chunks


def test_no_reading_or_older_than_6_hours_means_no_chunk():
    assert sensor_chunk(None, NOW) is None
    assert sensor_chunk(reading(minutes_ago=6 * 60 + 1), NOW) is None
    assert sensor_chunk(reading(minutes_ago=6 * 60 - 1), NOW) is not None
    ctx, _ = build_compact(DOCS, "q", "numbered", None)
    assert ctx.startswith("[1] Doc 1\n") and "Your field sensor now" not in ctx


def test_aware_timestamps_work_too():
    assert "(20 minutes ago)" in sensor_chunk(reading(naive=False), NOW)


def test_only_real_values_never_invented():
    chunk = sensor_chunk(reading(soil=0.0, temp=None), NOW)
    assert "Soil moisture: not reporting (the probe reads 0 %, likely disconnected)" in chunk
    assert "Air temperature: no value in this reading" in chunk
    assert "Soil temperature: not measured by this sensor node" in chunk


def test_v9_gets_no_sensor_data():
    ctx, _ = build_compact(DOCS, "q", "plain", sensor_chunk(reading(), NOW))
    assert ctx == "Text 1.\n\nText 2.\n\nText 3.\n\nText 4."


def test_sensor_only_context_when_nothing_retrieved():
    ctx, _ = build_compact([], "Is my soil too dry right now?", "numbered", sensor_chunk(reading(), NOW))
    assert ctx.startswith("[1] Your field sensor now") and "[2]" not in ctx


def test_the_refusal_retry_keeps_the_sensor_chunk(monkeypatch):
    seen = []
    monkeypatch.setattr(service, "complete", lambda q, context, lang, eng: seen.append(context) or "7-8 cm.")
    groq = [KnowledgeDoc(title="A", text="a", source="a.md", via="groq")]
    sarvam = [KnowledgeDoc(title="B", text="b", source="b.md", via="sarvam")]
    r = Retrieval(docs=groq, queries=["q"], methods={"groq": "g", "sarvam": "s"},
                  best_by_method={"groq": 0.9, "sarvam": 0.8}, hits_by_method={"groq": groq, "sarvam": sarvam}, k=3)
    chunk = sensor_chunk(reading(), NOW)
    orchestrator._retry_with_other_rewrite(r, "uttara illa", "first", "q", "q", "kn", "sarvam_finetuned", chunk)
    assert seen and seen[0].startswith("[1] Your field sensor now") and "[2] B\nb" in seen[0]


def test_status_lines_follow_gages_alert_thresholds():
    dry_hot_humid = sensor_chunk(reading(soil=15.0, temp=41.0, hum=90.0), NOW)
    assert "Soil moisture status: dry. Gage's own rule marks soil below 20 % as dry." in dry_hot_humid
    assert "Air temperature status: heat stress." in dry_hot_humid
    assert "Humidity status: too humid." in dry_hot_humid
    edge = sensor_chunk(reading(soil=20.0, temp=40.0, hum=85.0), NOW)   # alerts fire below / above
    assert "Soil moisture status: normal" in edge and "Air temperature status: normal" in edge
    assert "Humidity status: normal" in edge


def test_no_status_for_values_that_are_not_real():
    chunk = sensor_chunk(reading(soil=0.0, temp=None), NOW)
    assert "Soil moisture status" not in chunk and "Air temperature status" not in chunk
    assert "Humidity status: normal" in chunk


def test_which_questions_get_the_sensor_chunk():
    from backend.ai.prompt_builder import wants_sensor

    own_field = ["Is my soil too dry right now?", "Why are the leaves of my cane turning yellow?",
                 "Should I irrigate?", "Naanu irrigation madbeka?", "Soil moisture sari ideya?",
                 "Gadde onagide na?", "Iga neeru haakbeka?", "Will it rain today?", "ಮಣ್ಣಿನ ತೇವಾಂಶ ಸರಿ ಇದೆಯಾ?",
                 "ನನ್ನ ಬೆಳೆ ಹೇಗಿದೆ?", "temperature yeshtu ide?", "Humidity eshtu ide?", "ತಾಪಮಾನ ಎಷ್ಟು ಇದೆ?"]
    general = ["Sir every time watering how much depth I give, any standard number?",       # Q7
               "Prathi irrigation ge eshtu cm neeru hakbeku.", "ಪ್ರತಿ irrigation ಗೆ ಎಷ್ಟು cm water ಹಾಕ್ಬೇಕು?",
               "What is the FRP for sugarcane this season and how soon must the mill pay?",
               "How much fertilizer for sugarcane?"]
    assert all(wants_sensor(q) for q in own_field), [q for q in own_field if not wants_sensor(q)]
    assert not any(wants_sensor(q) for q in general), [q for q in general if wants_sensor(q)]
