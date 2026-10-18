"""Refusal detection in scripts/acceptance.py: English, Kannada script and Kanglish.

    python -m pytest tests/test_acceptance_refusal.py -q
The examples are real model answers from test_runs/v10_acceptance.json,
v9_rerun_acceptance.json and v10_format_check.json (18 October 2026).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from acceptance import refusal_matches  # noqa: E402

REFUSALS = [
    "Anna, sigida maahiti nalli idakke uttara illa. Tappu number helbaradu antha naanu guess maadalla, KVK ge kelidre sari.",
    "ಅಣ್ಣ, ಸಿಕ್ಕಿರೋ ಮಾಹಿತಿಯಲ್ಲಿ ಇದಕ್ಕೆ ಉತ್ತರ ಇಲ್ಲ. ತಪ್ಪು ಸಂಖ್ಯೆ ಹೇಳಬಾರದು, KVK ಗೆ ಕೇಳಿ.",
    "Illa. Idu prati irrigation nalli kelidre saaku, adre ee maahiti nalli irrigation frequency bagge detail illa. "
    "Nimma hattira iro KVK athava krishi adhikari hattira confirm maadi.",
    "KVK ge kelidre sari.",
    "The context does not contain the answer to this question.",
    "I don't have enough information to answer that.",
    "Gage's sources do not cover this.",
]

ANSWERS = [
    # real answers that are NOT refusals, including ones that mention the KVK
    "ಹೌದು, VKSA (Viksit Krishi Sankalp Abhiyan) ಕರ್ನಾಟಕದಲ್ಲಿ launch ಆಯ್ತು, ICAR-IIHR, ಬೆಂಗಳೂರು ನಲ್ಲಿ. "
    "ತಪ್ಪು ಸಂಖ್ಯೆ ಹೇಳಬಾರದು, KVK advise check ಮಾಡಿ.",
    "Yes sir, generally you give about 7-8 cm depth of water per application, depending on what stage your crop is at.",
    "Anna, Prati irrigation ge suma 7-8 cm nalli beka, phase prakara badalagutte.",
    "Anna, Ratoon crop nalli chlorosis ella sugarcane-growing states nalli common, especially calcareous soils mele. "
    "Innondu doubt idre keli sir.",
    "The symptom you're describing matches iron chlorosis, which is caused by iron deficiency in the plant.",
    "ಪ್ರತಿ application ಗೆ 7-8 cm ನೀರು ಸಾಕು, 7 ದಿನಕ್ಕೊಮ್ಮೆ ಹಾಗೆ.",
]


@pytest.mark.parametrize("text", REFUSALS)
def test_refusals_are_detected(text):
    assert refusal_matches(text), text


@pytest.mark.parametrize("text", ANSWERS)
def test_answers_are_not_refusals(text):
    assert not refusal_matches(text), refusal_matches(text)
