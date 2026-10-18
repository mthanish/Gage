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
                     "Soil temperature: not measured by this sensor node\n"
                     "Air temperature: 27.5 C\n"
                     "Humidity: 70 %")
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
