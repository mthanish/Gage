"""Does an answer refuse? Used by the v10 retry (orchestrator) and the acceptance test.

A refusal: the model says the information has no answer, or sends the farmer to ask
someone else instead of answering. Matched on the model's own words, lower-cased, in
English, Kannada script and romanised Kanglish. A referral after a real answer
("KVK advise check maadi") is not a refusal; "KVK ge keli(dre sari)" (just ask the
KVK) is. Tests: tests/test_acceptance_refusal.py (real model answers).
"""
import re

REFUSAL_PATTERNS = [re.compile(p) for p in (
    # English
    r"(?:does not|doesn't|do not|don't) cover this", r"(?:do not|don't) have enough (?:evidence|information)",
    r"not enough (?:evidence|information)",
    r"(?:context|information|document)s? (?:does not|doesn't|do not|don't) (?:contain|have|include|cover)",
    r"no answer (?:in|to)", r"(?:is|are) not in the (?:context|information|documents?)",
    r"(?:cannot|can't|unable to) (?:answer|find (?:the|an|this) answer)",
    # Kannada script
    r"ಉತ್ತರ ಇಲ್ಲ", r"ಸಾಕಷ್ಟು (?:ಪುರಾವೆ|ಸಾಕ್ಷ್ಯ|ಮಾಹಿತಿ)", r"ಮಾಹಿತಿಯಲ್ಲಿ(?: \S+){0,3} ಉತ್ತರ ಇಲ್ಲ",
    r"(?:kvk|ಕೆವಿಕೆ) ಗೆ ಕೇಳ",
    # Romanised Kanglish ("sigida maahiti nalli idakke uttara illa", "KVK ge kelidre sari")
    r"uttara illa", r"uttara gottilla", r"maahiti\w*(?: \w+){0,5} (?:uttara|detail|vivara|maahiti) illa",
    r"\bmaahiti illa", r"maahiti\w*(?: \w+){0,2} (?:yenu |enu )?idilla",   # "sigida maahiti nalli yenu idilla"
    r"\bkvk ge keli", r"krishi adhikari\w*(?: \w+){0,2} (?:keli|kelidre|confirm maadi)",
)]


def refusal_matches(text: str) -> list[str]:
    """The refusal patterns found in `text` (empty list: not a refusal)."""
    low = (text or "").lower()
    return [p.pattern for p in REFUSAL_PATTERNS if p.search(low)]


def is_refusal(text: str) -> bool:
    return bool(refusal_matches(text))
