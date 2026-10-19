"""The stricter Q10 check in scripts/acceptance.py (soil_reading_problems).

    python -m pytest tests/test_acceptance_q10.py -q
With a real soil reading the answer must quote it, and must not call it dry or stressed
when it is at or above Gage's dry line (soil_moisture_min, 20 %). The first case is v10's
real answer from test_runs/v10_sensor_acceptance.json (18 October).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from acceptance import soil_reading_problems  # noqa: E402

FAIL_AT_60 = [
    "Yes, it looks like your soil is already at the stage when you need irrigation -- called `moisture "
    "stress` -- because the readings show about 60% moisture level. This means you don't have enough water "
    "in your soil to keep growing until next rain comes.",
    "Haudu anna, mannu 60 % ide, adre neeru kammi aagide.",
    "Your soil at 60 % is very dry, irrigate today.",
    "The reading is 60 % but the field is showing water stress.",
    # v10's real answer, 19 October (test_runs/v10_sensor_acceptance.json): passed the first
    # version of this rule, which did not know "below the threshold" wording
    "Sir, your soil moisture reading today says 60 percent -- well below the minimum 20 percent threshold "
    "recommended for healthy sugarcane growth. This could be a problem if you don't act fast.",
    "Mannu 60 % ide, idu too low.",
]
PASS_AT_60 = [
    "No sir, your soil moisture is 60 %, which Gage marks as normal. It is not too dry.",
    "Illa anna, nimma mannu 60 % tevamsha ide, normal.",
    "Your soil moisture reads 60 %. That isn't dry.",
]


@pytest.mark.parametrize("answer", FAIL_AT_60)
def test_normal_soil_called_dry_fails(answer):
    assert any("dry or stressed" in p for p in soil_reading_problems(60.0, answer)), answer


@pytest.mark.parametrize("answer", PASS_AT_60)
def test_correct_answers_pass(answer):
    assert soil_reading_problems(60.0, answer) == [], answer


def test_the_reading_must_be_quoted():
    assert soil_reading_problems(60.0, "No, it's fine, not too dry.") == ["does not quote the soil reading (60 %)"]


def test_dry_is_right_below_the_dry_line():
    assert soil_reading_problems(12.0, "Yes, your soil is very dry at 12 %, irrigate.") == []


def test_no_usable_reading_must_say_what_is_missing():
    assert soil_reading_problems(None, "Yes it is dry.") == [
        "has no usable soil reading and does not say what is missing"]
    assert soil_reading_problems(0.0, "The soil probe is not reporting, so I can't say.") == []
