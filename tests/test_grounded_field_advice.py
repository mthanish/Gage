"""Regression coverage through the real /chat endpoint with local DB + faked model."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.ai import claim_check, field_advice, knowledge, service
from backend.database import Base, SessionLocal, engine
from backend.dependencies import get_current_farmer
from backend.models import Conversation, Farm, Farmer, Node, NodeHealth, SensorReading
from backend.routers.chat import router


@pytest.fixture
def farm_client():
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        farmer = Farmer(phone=f"field-test-{db.query(Farmer).count()}", password_hash="test")
        db.add(farmer)
        db.flush()
        farm = Farm(name="test", farmer_id=farmer.id)
        db.add(farm)
        db.flush()
        fid, farmer_id = farm.id, farmer.id
        node = Node(id=f"test-field-{fid}", farm_id=fid, api_key=f"test-key-{fid}")
        db.add(node)
        db.commit()
        node_id = node.id
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_farmer] = lambda: SimpleNamespace(id=farmer_id)
    client = TestClient(app)

    def post(q):
        r = client.post("/chat", json={"farm_id": fid, "question": q})
        assert r.status_code == 200, r.text
        return r.json()

    def insert(soil=60, age=10, status="online", second=False):
        now = datetime.now(timezone.utc)
        which = node_id + ("-second" if second else "")
        with SessionLocal() as db:
            if second:
                db.add(Node(id=which, farm_id=fid, api_key=f"test-{which}"))
            h = db.get(NodeHealth, which) or NodeHealth(node_id=which)
            h.status, h.last_seen = status, now
            db.add(h)
            db.add(SensorReading(node_id=which, farm_id=fid, temperature=29,
                                 humidity=70, soil_moisture=soil,
                                 timestamp=now - timedelta(seconds=age)))
            db.commit()
    return post, insert, fid


@pytest.fixture
def forbid_model(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Current field answers must never call an LLM or retrieval")
    monkeypatch.setattr(service, "get_llm", fail)
    monkeypatch.setattr(knowledge, "retrieve", fail)
    monkeypatch.setattr(claim_check, "check", fail)


@pytest.mark.parametrize("soil,expected", [(60, "not too dry"), (12, "below Gage's dry threshold"),
                                         (20, "not too dry"), (80, "not too dry"),
                                         (95, "above Gage's wet threshold")])
def test_actual_threshold_answers(farm_client, forbid_model, soil, expected):
    post, insert, fid = farm_client
    insert(soil)
    result = post("Is my soil too dry right now?")
    assert f"{soil} %" in result["answer"] and expected in result["answer"]
    assert result["fact_check"] == "deterministic"
    with SessionLocal() as db:
        turn = db.execute(select(Conversation).where(Conversation.farm_id == fid)).scalar_one()
        assert turn.answer == result["answer"]


@pytest.mark.parametrize("soil,age,status,reason", [(0, 10, "online", "not reporting"),
                                                     (60, 3601, "online", "old reading"),
                                                     (60, -60, "online", "capture time unknown"),
                                                     (60, 10, "offline", "node offline"),
                                                     (None, 10, "online", "no measurement"),
                                                     (105, 10, "online", "invalid")])
def test_abstains_with_missing_stale_invalid_or_offline(farm_client, forbid_model, soil, age, status, reason):
    post, insert, _ = farm_client
    insert(soil, age=age, status=status)
    result = post("Should I irrigate?")["answer"]
    assert reason in result and "cannot determine" in result and "Confidence: Low" in result
    assert "below Gage's dry threshold" not in result


def test_no_sensor_and_disease_without_evidence(farm_client, forbid_model):
    post, _, _ = farm_client
    assert "cannot determine" in post("Is my soil dry?")["answer"]
    result = post("Do I have red rot on my crop?")["answer"]
    assert "cannot confirm or rule out disease" in result
    assert "does not analyse crop photos" in result


def test_multiple_nodes_with_conflicting_states(farm_client, forbid_model):
    post, insert, _ = farm_client
    insert(15)
    insert(65, second=True)
    answer = post("Should I irrigate?")["answer"]
    assert "15 %" in answer and "65 %" in answer
    assert "readings disagree" in answer and "Confidence: Low" in answer


def test_fresh_and_stale_nodes_are_not_averaged(farm_client, forbid_model):
    post, insert, _ = farm_client
    insert(15)
    insert(65, age=5000, second=True)
    answer = post("Should I irrigate?")["answer"]
    assert "15 %" in answer and "old reading" in answer
    assert "cannot determine" in answer and "65 %" not in answer


def test_kannada_and_romanised_question(farm_client, forbid_model):
    post, insert, _ = farm_client
    insert(60)
    assert "60 %" in post("Naanu irrigation madbeka?")["answer"]
    result = post("ಮಣ್ಣಿನ ತೇವಾಂಶ ಸರಿ ಇದೆಯಾ?")
    assert result["language"] == "kn" and "60 %" in result["answer"]
    assert "Gage ಎಚ್ಚರಿಕೆ ಮಿತಿಯೊಳಗೆ" in result["answer"]


def fake_rag(monkeypatch, raw):
    doc = knowledge.KnowledgeDoc("Irrigation", "Give 7-8 cm per irrigation.", "test.md")
    monkeypatch.setattr(knowledge, "retrieve", lambda *a, **k: knowledge.Retrieval(docs=[doc], queries=["q"]))
    monkeypatch.setattr(service, "get_llm", lambda *a: SimpleNamespace(prompt_style="structured"))
    def generate(question, context, *a):
        assert "60.0" not in context and "test-field-" not in context
        return raw
    monkeypatch.setattr(service, "complete", generate)


def test_general_question_stays_on_rag_and_validated_answer_returns(farm_client, monkeypatch):
    post, insert, _ = farm_client
    insert(60)
    assert field_advice.classify("Prathi irrigation ge eshtu cm neeru hakbeku.") is None
    assert field_advice.classify("What is soil moisture?") is None
    assert field_advice.classify("What are the symptoms of red rot?") is None
    assert field_advice.classify("How to control red rot?") is None
    assert field_advice.classify("How can I prevent red rot?") is None
    assert field_advice.classify("What is my crop condition today?") is not None
    fake_rag(monkeypatch, "Give 7-8 cm per irrigation.")
    monkeypatch.setattr(claim_check, "_grounding", lambda *a: [{"claim": "7-8 cm per irrigation", "status": "supported", "reason": "reference"}])
    assert post("How much water per irrigation?")["answer"] == "Give 7-8 cm per irrigation."


@pytest.mark.parametrize("mode", ["unsupported", "unavailable", "empty"])
def test_unverified_general_generation_not_returned_or_saved(farm_client, monkeypatch, mode):
    post, insert, fid = farm_client
    insert(60)
    fake_rag(monkeypatch, "Your field has 99 % soil moisture.")
    def check(*a):
        if mode == "unavailable":
            raise TimeoutError("fake timeout")
        if mode == "empty":
            return []
        return [{"claim": "field has 99% moisture", "status": "contradicted", "reason": "no current field evidence"}]
    monkeypatch.setattr(claim_check, "_grounding", check)
    result = post("How much water per irrigation?")
    assert "could not verify" in result["answer"] and "99" not in result["answer"]
    assert result["raw_answer"] is None and result["unsupported_claims"] == []
    with SessionLocal() as db:
        turn = db.execute(select(Conversation).where(Conversation.farm_id == fid)).scalar_one()
        assert turn.answer == result["answer"]


def test_even_checker_supported_current_claim_is_withheld(farm_client, monkeypatch):
    post, _, _ = farm_client
    fake_rag(monkeypatch, "Your field is dry.")
    monkeypatch.setattr(claim_check, "_grounding", lambda *a: [{"claim": "dry field", "status": "supported", "reason": "fake"}])
    assert "could not verify" in post("How much water per irrigation?")["answer"]


def test_soil_temperature_not_measured(farm_client, forbid_model):
    post, insert, _ = farm_client
    insert(60)
    assert "not soil temperature" in post("What is my soil temperature?")["answer"]


@pytest.mark.skipif(not hasattr(SensorReading, "timestamp_quality"), reason="sensor branch not integrated")
@pytest.mark.parametrize("quality,soil,expected", [("device", 0, "below Gage's dry threshold"),
                                                   ("received", 0, "not reporting"),
                                                   ("unknown", 12, "cannot determine")])
def test_sensor_branch_quality_compatibility(farm_client, forbid_model, quality, soil, expected):
    post, insert, fid = farm_client
    insert(soil)
    with SessionLocal() as db:
        reading = db.execute(select(SensorReading).where(SensorReading.farm_id == fid)).scalar_one()
        reading.timestamp_quality = quality
        db.commit()
    assert expected in post("Should I irrigate?")["answer"]


def test_conditional_general_recommendation_does_not_claim_current_field():
    from backend.ai.orchestrator import _claims_current_field
    assert not _claims_current_field("If your soil is dry, check the crop stage before irrigating.")
    assert _claims_current_field("Your soil is dry.")
