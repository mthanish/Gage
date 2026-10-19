"""Acceptance Q11, "Naanu irrigation madbeka?": the 7-8 cm irrigation depth, no refusal.

    python -m pytest tests/test_acceptance_q11.py -q
The two answers are v10's real outputs from test_runs/irrigation_madbeka_debug.json
(2026-10-19): before ff15728 / after af5ea53, and with ff15728's rewrite prompt.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from acceptance import QUESTIONS, judge  # noqa: E402

Q11 = next(q for q in QUESTIONS if q["id"] == "Q11")
SOURCES = [{"source": "irrigation/01_irrigation_water_management.md", "section": s, "score": 0.9}
           for s in ("Sugarcane Irrigation Water Management — Main Information",
                     "Sugarcane Irrigation Water Management — Summary",
                     "Sugarcane Irrigation Water Management — Key Facts")]
GOOD = ("Anna, irrigation water depth 7-8 cm prati application ge recommend maadtare, frequency crop phase "
        "prakara vary aaguthe -- germination phase nalli (1-35 dina after planting), tillering phase nalli "
        "(36-100 dina), grand growth phase nalli (101-270 dina), maturity phase nalli (271 dina tanaka, harvest).")
REFUSAL = ("Anna, sigida maahiti nalli idakke uttara illa. Tappu number helbaradu antha naanu guess maadalla, "
           "KVK ge kelidre sari.")


def _res(answer, sources=SOURCES):
    return {"status": 200, "body": {"answer": answer, "raw_answer": answer, "sources": sources,
                                    "unsupported_claims": [], "fact_check_note": None}}


def test_q11_is_in_the_acceptance_set():
    assert Q11["q"] == "Naanu irrigation madbeka?" and len(QUESTIONS) == 11


def test_the_7_8_cm_answer_passes():
    ok, reasons, cols = judge(Q11, _res(GOOD))
    assert ok, reasons
    assert cols["doc_ok"] and cols["key_facts_ok"] and not cols["refused"]


def test_the_refusal_fails():
    ok, reasons, cols = judge(Q11, _res(REFUSAL))
    assert not ok and cols["refused"] and "refused" in reasons


def test_an_answer_without_the_depth_fails():
    ok, reasons, _ = judge(Q11, _res("Haudu anna, Karnataka dalli season ge 32 irrigation beku."))
    assert not ok and any("missing one of" in r for r in reasons)


def test_the_wrong_document_fails():
    other = [{"source": "soil/01_soil_health_management.md", "section": "Soil — Summary", "score": 0.9}]
    ok, reasons, _ = judge(Q11, _res(GOOD, other))
    assert not ok and any("expected document" in r for r in reasons)
