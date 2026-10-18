"""Keep the farmer's numbers and units through query rewriting.

Sarvam's translation can change units ("eshtu cm" came back as "cubic decimeters",
test_runs/services_check.json) and a rewrite can drop or reword numbers. Retrieval
needs them: the knowledge base says "7-8 cm", not "70-80 mm". So after a rewrite,
every number and unit in the question that the rewrite lost is added back, verbatim.
Kannada digits are written as 0-9 first.
"""
import re

from backend.ai.number_check import _normalise_text

UNITS = ("t/ha", "kg/ha", "cm", "mm", "kg", "ha", "ppm", "per cent", "percent", "%")
_UNIT = "|".join(re.escape(u) for u in UNITS)
_NUM = r"\d+(?:[.,]\d+)?"
# a number or a range ("7-8", "7 to 8"), with its unit if one follows; not a digit
# that is part of a name such as FeSO4
_QUANTITY = re.compile(rf"(?<![a-z\d.,]){_NUM}(?:\s*(?:-|–|to)\s*{_NUM})?(?:\s*(?:{_UNIT})(?![a-z]))?", re.I)
_BARE_UNIT = re.compile(rf"(?<![a-z0-9/])(?:{_UNIT})(?![a-z])", re.I)


def _key(text: str) -> str:
    """Compare ignoring spaces, case and dash style."""
    return re.sub(r"\s+", "", text.replace("–", "-")).lower()


def protected(question: str) -> list[str]:
    """Numbers, ranges and units in the question, as written (Kannada digits as 0-9)."""
    q = _normalise_text(question)
    spans = [m.group(0).strip() for m in _QUANTITY.finditer(q)]
    taken = " ".join(spans).lower()
    for m in _BARE_UNIT.finditer(q):
        if m.group(0).lower() not in taken:
            spans.append(m.group(0))
    out, seen = [], set()
    for sp in spans:
        if _key(sp) not in seen:
            seen.add(_key(sp))
            out.append(sp)
    return out


def keep_units_and_numbers(question: str, rewrite: str) -> str:
    """`rewrite` with every number and unit of `question` that it lost added at the end."""
    have = _key(_normalise_text(rewrite))
    missing = [sp for sp in protected(question) if _key(sp) not in have]
    return f"{rewrite.rstrip()} {' '.join(missing)}" if missing else rewrite
