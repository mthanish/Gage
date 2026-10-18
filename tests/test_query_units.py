"""Numbers and units survive query rewriting (backend/ai/query_units.py).

    python -m pytest tests/test_query_units.py -q
    GAGE_LIVE=1 python -m pytest tests/test_query_units.py -q -s   # + real Sarvam and Groq rewrites
The offline tests use rewrites the services really produced or could produce; the live
test sends the 7-8 cm question through Gage's own rewrite functions (3 Sarvam calls:
transliterate + translate for Kanglish, translate for Kannada; 2 Groq calls).
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.ai.query_units import keep_units_and_numbers, protected  # noqa: E402

Q_KANGLISH = "Prathi irrigation ge 7-8 cm neeru saaku na?"
Q_KANNADA = "ಪ್ರತಿ irrigation ಗೆ ೭-೮ cm ನೀರು ಸಾಕಾ?"


def test_the_7_8_cm_question_keeps_its_range_and_unit():
    # a translation that converted the unit and split the range
    out = keep_units_and_numbers(Q_KANGLISH, "Is 7 to 8 cubic decimeters of water enough for each irrigation?")
    assert "7-8 cm" in out


def test_kannada_digits_become_0_9_and_are_kept():
    assert protected(Q_KANNADA) == ["7-8 cm"]
    assert keep_units_and_numbers(Q_KANNADA, "Is water enough for each irrigation?").endswith("7-8 cm")


def test_a_bare_unit_is_kept():
    # the real Sarvam output for this question on 18 October (test_runs/services_check.json)
    src = "Prathi irrigation ge eshtu cm neeru hakbeku."
    assert keep_units_and_numbers(src, "How many cubic decimeters of water are required for each irrigation?") \
        .endswith(" cm")


def test_nothing_added_when_the_rewrite_kept_them():
    rw = "sugarcane irrigation 7-8 cm per irrigation"
    assert keep_units_and_numbers(Q_KANGLISH, rw) == rw
    assert keep_units_and_numbers(Q_KANGLISH, "irrigation 7 – 8 CM depth") == "irrigation 7 – 8 CM depth"


@pytest.mark.parametrize("question, expected", [
    ("FeSO4 25 kg/ha haakbeka?", ["25 kg/ha"]),
    ("press mud 5 t/ha mattu iron pyrite 2 t/ha", ["5 t/ha", "2 t/ha"]),
    ("Fe 4.2 ppm kammi idre enu?", ["4.2 ppm"]),
    ("0.5% ferrous sulphate spray", ["0.5%"]),
    ("2 percent FeSO4 solution", ["2 percent"]),
    ("1,878 mm water beku", ["1,878 mm"]),
    ("2 ha ge eshtu kg urea?", ["2 ha", "kg"]),
    ("Prathi irrigation ge eshtu neeru hakbeku?", []),
])
def test_units_and_numbers_found(question, expected):
    assert protected(question) == expected


def test_words_are_not_units():
    # "hakbeku", "kammi", "madi": no unit inside a word
    assert protected("hakbeku kammi madi chennagide") == []


@pytest.mark.skipif(os.environ.get("GAGE_LIVE") != "1", reason="live Sarvam/Groq calls: set GAGE_LIVE=1")
def test_live_rewrites_keep_7_8_cm():
    import truststore

    truststore.inject_into_ssl()      # as backend/main.py does
    from backend.ai import knowledge

    for q in (Q_KANGLISH, Q_KANNADA):
        for name, fn in (("sarvam", knowledge._sarvam_english), ("groq", knowledge._groq_english)):
            out = fn(q)
            print(f"{name}: {q!r} -> {out!r}")
            assert "7-8cm" in out.replace(" ", "").replace("–", "-").lower(), (name, q, out)
