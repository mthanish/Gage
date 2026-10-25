"""Fact-check text stays out of the farmer's answer; crop-status questions find the disease docs.

    python -m pytest tests/test_answer_display.py -q
Offline: the Groq fact check is faked; the anchor is a pure text rule.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.ai import claim_check  # noqa: E402
from backend.ai.knowledge import anchor_sugarcane  # noqa: E402

CTX = "Foliar spray of 2% FeSO4 with 0.5% MnSO4 and 2% urea. Gypsum is a sulphur source."


@pytest.fixture
def grounding(monkeypatch):
    def set_claims(claims):
        monkeypatch.setattr(claim_check, "_grounding", lambda a, c: claims)
    return set_claims


@pytest.mark.parametrize("lang, note_start", [("en", "Some details"), ("kn", "ಈ ಉತ್ತರದ")])
def test_flagged_answer_reaches_the_farmer_unchanged_with_a_soft_note(grounding, lang, note_start):
    grounding([{"claim": "Gypsum supplies iron", "status": "contradicted", "reason": ""}])
    answer = "Gypsum supplies iron; apply 75 kg/ha."
    r = claim_check.check(answer, CTX, lang)
    assert r.answer == answer                                   # no QA text in the answer
    assert r.note.startswith(note_start)
    for qa in ("double-check", "ದಯವಿಟ್ಟು", "Gypsum", "75 kg", "contradicts"):
        assert qa not in r.note                                 # the note names no QA details
    assert "Gypsum supplies iron" in r.review and "75 kg" in r.review   # details: logs only


def test_clean_answer_has_no_note(grounding):
    grounding([{"claim": "Spray 2% FeSO4", "status": "supported", "reason": ""}])
    r = claim_check.check("Spray 2% FeSO4.", CTX)
    assert (r.answer, r.note, r.review) == ("Spray 2% FeSO4.", "", "")


def test_unavailable_check_is_logged_not_shown(monkeypatch):
    def boom(a, c):
        raise TimeoutError("grounding timed out")
    monkeypatch.setattr(claim_check, "_grounding", boom)
    r = claim_check.check("Spray 2% FeSO4.", CTX)
    assert r.answer == "Spray 2% FeSO4." and r.note == "" and "only the local" in r.review


def test_chat_response_has_the_note_field():
    from backend.schemas import ChatResponse, VoiceAnswer

    assert "fact_check_note" in ChatResponse.model_fields and "fact_check_note" in VoiceAnswer.model_fields


@pytest.mark.parametrize("english, anchored", [
    # Sarvam's literal translations of the 2026-10-19 false refusals
    ("How is my crop?", "How is my sugarcane crop? health, disease and pest symptoms"),
    ("Do I have any disease?",
     "Do I have any disease in my sugarcane crop? disease symptoms and identification"),
    ("Any pests?", "Any pests in my sugarcane crop? pest symptoms and identification"),
    ("Are there pests in my field?", "Are there pests in my sugarcane field?"),
    ("How are my plants?", "How are my sugarcane plants? health, disease and pest symptoms"),
    # already about sugarcane, or not about the crop: unchanged
    ("How is the cane?", "How is the cane?"),
    ("When to apply urea for sugarcane?", "When to apply urea for sugarcane?"),
    ("How much water per irrigation?", "How much water per irrigation?"),
    ("Is my soil too dry?", "Is my soil too dry?"),
    ("Should I do irrigation?", "Should I do irrigation?"),      # "Naanu irrigation madbeka?"
])
def test_anchor_sugarcane(english, anchored):
    assert anchor_sugarcane(english) == anchored


def test_groq_rewrite_prompt_has_no_crop_status_rules():
    """ff15728 added crop-status rules to the Groq rewrite prompt; Groq then padded
    "Naanu irrigation madbeka?" into "sugarcane irrigation requirement for current growth
    stage and rainfall conditions", which dropped the 7-8 cm Key Facts chunk and v10
    refused. Crop-status questions are handled by anchor_sugarcane instead."""
    from backend.ai.groq_client import _REWRITE_SYSTEM

    for rule in ("hegide", "symptoms", "my crop", "ide na"):
        assert rule not in _REWRITE_SYSTEM
