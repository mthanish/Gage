"""Deterministic farm status from actual fresh measurements, not model inference."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
import re

from backend.config import get_settings


@dataclass(frozen=True)
class FieldAnswer:
    answer: str
    evidence: str


_CURRENT = re.compile(r"\b(?:my|our|this|now|today|currently|current|latest|recent|nanna|nana|namma|nimma|iga|ivattu|ideya|idaya|hegide|(?:eshtu|yeshtu) ide|ide na|sari ideya|onagide|onagidya|onagidiya|readings?|sensors?)\b|ನನ್ನ|ನಮ್ಮ|ಈಗ|ಇವತ್ತು|ಇದೆಯಾ|ಇದೆ|ಹೇಗಿದೆ|ಎಷ್ಟು", re.I)
_GENERAL = re.compile(r"\b(?:what (?:is|are)|define|meaning of|explain|how (?:does|do) .*work|how to (?:measure|prevent|control|treat|identify|manage|detect|recognise|recognize)|how (?:can|should) (?:i|we) (?:prevent|control|treat|identify|manage)|general(?:ly)?|symptoms of|causes of|prevention of|treatment for|for sugarcane|for rice|for plants|ideal|optimal|recommended|best)\b", re.I)
_QUANTITY = re.compile(r"\b(?:per irrigation|each irrigation|every (?:time|irrigation)|prathi|prati|standard (?:depth|number)|how much water (?:does|do))\b|ಪ್ರತಿ", re.I)
_IRRIGATION = re.compile(r"\b(?:should (?:i|we) (?:irrigate|water)|(?:do|does) (?:i|we|my .*?) need (?:to irrigate|water|irrigation)|need (?:to irrigate|watering)|(?:can|must) i (?:irrigate|water)|(?:irrigation|water) (?:today|now)|irrigation ma?adbeka|neeru haa?kbeka|neeru bidbeka|neeru kodbeka)\b|ನೀರು ಹಾಕಬೇಕಾ|ನೀರು ಹಾಕ್ಬೇಕಾ|ನೀರು ಬಿಡಬೇಕಾ|ನೀರಾವರಿ ಮಾಡಬೇಕಾ", re.I)
_SOIL = re.compile(r"\b(?:soil|moisture|dry|wet|waterlog\w*|mannu|gadde|tevamsha|tevaamsha|onag\w*)\b|ಮಣ್ಣು|ಮಣ್ಣಿನ|ತೇವಾಂಶ|ಒಣಗ|ಗದ್ದೆ", re.I)
_TEMP = re.compile(r"\b(?:temperature|temp|thapamana|taapamaana|ushnamsha)\b|ತಾಪಮಾನ|ಉಷ್ಣಾಂಶ", re.I)
_HUMIDITY = re.compile(r"\b(?:humidity|humid)\b|ಆರ್ದ್ರತೆ", re.I)
_HEALTH = re.compile(r"\b(?:disease\w*|pest\w*|red rot|smut|rust|fungus|infection|infected|lesion\w*|spot\w*|wilting|wilt|yellow\w*|chlorosis|mosaic|viral|leaves|leaf|plant health|crop health|crop status|roga|rogha|keeta)\b|ರೋಗ|ಕೀಟ|ಎಲೆ|ಹಳದಿ", re.I)
_STATUS = re.compile(r"\b(?:crop|field|plant\w*|cane|sensor readings|gadde|hola|bele)\b|ಬೆಳೆ|ಗದ್ದೆ|ಹೊಲ", re.I)


def classify(question: str) -> tuple[str, ...] | None:
    """Specific real-field status vs general reference question (English/Kannada/romanised)."""
    q = question.casefold().strip()
    current, general = bool(_CURRENT.search(q)), bool(_GENERAL.search(q))
    if _QUANTITY.search(q) and not _IRRIGATION.search(q):
        return None
    if _HEALTH.search(q) and (current or not general):
        return ("health",)
    if _IRRIGATION.search(q):
        return ("soil",)
    if re.search(r"\bsoil temperature\b|ಮಣ್ಣಿನ ತಾಪಮಾನ", q) and (current or not general):
        return ("soil_temperature",)
    metrics = tuple(m for m, p in (("soil", _SOIL), ("temperature", _TEMP), ("humidity", _HUMIDITY)) if p.search(q))
    if metrics and (current or not general):
        if current or not re.search(r"\b(?:how much|how often|how to|why)\b", q):
            return metrics
    if _STATUS.search(q) and (re.search(r"\b(?:how (?:is|are)|status|condition|doing|healthy|okay)\b|ಹೇಗಿದೆ|hegide", q)
                               or (current and not general and len(q.split()) <= 5)):
        return ("soil", "temperature", "humidity", "health")
    return None


_METRICS = {"soil": "soil_moisture", "temperature": "temperature", "humidity": "humidity"}
_NAMES = {"en": {"soil": "Soil moisture", "temperature": "Air temperature", "humidity": "Humidity"},
          "kn": {"soil": "ಮಣ್ಣಿನ ತೇವಾಂಶ", "temperature": "ಗಾಳಿಯ ತಾಪಮಾನ", "humidity": "ಆರ್ದ್ರತೆ"}}
_REASONS = {"en": {"missing": "no measurement", "stale": "old reading", "offline": "node offline", "invalid": "invalid measurement", "clock": "capture time unknown", "disconnected": "probe not reporting (0% is Gage's disconnect marker)"},
            "kn": {"missing": "ಮಾಪನ ಇಲ್ಲ", "stale": "ಹಳೆಯ ಮಾಪನ", "offline": "ಸಾಧನ ಸಂಪರ್ಕದಲ್ಲಿಲ್ಲ", "invalid": "ಅಮಾನ್ಯ ಮಾಪನ", "clock": "ಮಾಪನದ ಸಮಯ ತಿಳಿದಿಲ್ಲ", "disconnected": "ಸಂವೇದಕದ ವರದಿ ಇಲ್ಲ (0% ಸಂಪರ್ಕ ಕಡಿತದ ಗುರುತು)"}}


def _utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _state(metric, value, s):
    if metric == "soil":
        return "low" if value < s.soil_moisture_min else "high" if value > s.soil_moisture_max else "normal"
    return "high" if value > (s.temperature_max if metric == "temperature" else s.humidity_max) else "normal"


def _failure(reading, health, metric, now, s):
    if reading is None:
        return "missing"
    if getattr(reading, "timestamp_quality", None) == "unknown" or reading.timestamp is None:
        return "clock"
    age = (now - _utc(reading.timestamp)).total_seconds()
    if age < 0:
        return "clock"
    if age > getattr(s, "sensor_fresh_seconds", s.offline_seconds):
        return "stale"
    if health is not None:
        seen = getattr(health, "last_seen", None)
        if health.status == "offline" or (seen is not None and (now - _utc(seen)).total_seconds() > s.offline_seconds):
            return "offline"
    v = getattr(reading, _METRICS[metric], None)
    if v is None:
        return "missing"
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        return "invalid"
    # New device-clock firmware emits null for a suspect rail/probe. Its
    # calibrated 0% value is real; legacy 0% was an ambiguous sentinel.
    if metric == "soil" and v == 0 and getattr(reading, "timestamp_quality", None) != "device":
        return "disconnected"
    lo, hi = (-40, 80) if metric == "temperature" else (0, 100)
    return None if lo <= v <= hi else "invalid"


def _threshold_text(metric, s, lang):
    if lang == "kn":
        return {"soil": f"Gage ನಿಯಮ: {s.soil_moisture_min:g}% ಕ್ಕಿಂತ ಕಡಿಮೆ ಒಣ; {s.soil_moisture_max:g}% ಕ್ಕಿಂತ ಹೆಚ್ಚು ತೇವ.", "temperature": f"Gage ನಿಯಮ: {s.temperature_max:g}°C ಕ್ಕಿಂತ ಹೆಚ್ಚು ಬಿಸಿ ಎಚ್ಚರಿಕೆ.", "humidity": f"Gage ನಿಯಮ: {s.humidity_max:g}% ಕ್ಕಿಂತ ಹೆಚ್ಚು ಆರ್ದ್ರತೆ ಎಚ್ಚರಿಕೆ."}[metric]
    return {"soil": f"Gage flags below {s.soil_moisture_min:g} % as dry and above {s.soil_moisture_max:g} % as wet (waterlogging risk).", "temperature": f"Gage flags air above {s.temperature_max:g} °C as heat risk.", "humidity": f"Gage flags above {s.humidity_max:g} % as high humidity (disease risk, not diagnosis)."}[metric]


def _render_metric(metric, readings, health, now, s, lang):
    name, unit = _NAMES[lang][metric], " °C" if metric == "temperature" else " %"
    observations, states, missing = [], set(), False
    for node, r in (readings or {"": None}).items():
        prefix = f"{name} ({node})" if node else name
        failure = _failure(r, health.get(node), metric, now, s)
        if failure:
            missing = True
            observations.append(f"{prefix}: {_REASONS[lang][failure]}.")
            continue
        value = getattr(r, _METRICS[metric])
        state = _state(metric, value, s)
        states.add(state)
        labels = {"en": {"low": "below dry threshold", "high": "above alert threshold", "normal": "within Gage's alert thresholds"}, "kn": {"low": "ಒಣ ಮಿತಿಗಿಂತ ಕಡಿಮೆ", "high": "ಎಚ್ಚರಿಕೆ ಮಿತಿಗಿಂತ ಹೆಚ್ಚು", "normal": "Gage ಎಚ್ಚರಿಕೆ ಮಿತಿಯೊಳಗೆ"}}
        taken = _utc(r.timestamp).astimezone(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST")
        observations.append(f"{prefix}: {value:g}{unit}, {labels[lang][state]} ({taken}).")
    conflict = len(states) > 1
    uncertain = missing or not states or conflict
    if lang == "kn":
        conclusion = ("ಎಲ್ಲಾ ಸಾಧನಗಳಿಂದ ವಿಶ್ವಾಸಾರ್ಹ ಹೊಸ ಮಾಪನ ಸಿಗುವವರೆಗೆ ಕ್ಷೇತ್ರದ ಸ್ಥಿತಿ ನಿರ್ಧರಿಸಲಾಗದು. ಸಂಪರ್ಕ ಮತ್ತು ಸಂವೇದಕಗಳನ್ನು ಪರಿಶೀಲಿಸಿ." if uncertain else
                      "ಮಣ್ಣು ಕಡಿಮೆ ತೇವವಿದೆ; ನೀರಾವರಿ ಮೊದಲು ಮಣ್ಣನ್ನು ಕೈಯಿಂದ ಪರಿಶೀಲಿಸಿ." if metric == "soil" and states == {"low"} else
                      "ಮಣ್ಣು ಹೆಚ್ಚು ತೇವವಿದೆ; ನೀರು ಹಾಕುವ ಮೊದಲು ಒಳಚರಂಡಿ ಮತ್ತು ಮಣ್ಣನ್ನು ಪರಿಶೀಲಿಸಿ." if metric == "soil" and states == {"high"} else
                      "ಮಣ್ಣಿನ ಮಾಪನವು ಒಣ ಎಚ್ಚರಿಕೆ ನೀಡುವುದಿಲ್ಲ; ನೀರಾವರಿ ನಿರ್ಧಾರಕ್ಕೆ ಬೆಳೆ ಹಂತ ಮತ್ತು ನೈಜ ಮಣ್ಣನ್ನು ಪರಿಶೀಲಿಸಿ." if metric == "soil" else
                      "ಇದು ಸಂವೇದಕ ಮಿತಿ ಮಾತ್ರ; ಬೆಳೆಯ ಆರೋಗ್ಯದ ಖಚಿತ ನಿರ್ಣಯವಲ್ಲ.")
    else:
        conclusion = ("The node readings disagree; I cannot determine a farm-wide status. Check the separate plots and sensors." if conflict else
                      "I cannot determine the current field status from the available measurements. Check the probe and reconnect the reporting nodes." if uncertain else
                      "The measured soil is below Gage's dry threshold. Check the actual soil and crop stage before deciding how much to irrigate." if metric == "soil" and states == {"low"} else
                      "The measured soil is above Gage's wet threshold. Check drainage and hold additional irrigation until you confirm conditions." if metric == "soil" and states == {"high"} else
                      "The measured soil is not too dry by Gage's rule. Do not irrigate solely because of this reading; check crop stage and the actual soil." if metric == "soil" else
                      "This is a sensor threshold assessment, not confirmation of crop health or stress.")
    return observations, [_threshold_text(metric, s, lang), conclusion], uncertain


def answer(ctx, question: str, language: str, now: datetime | None = None) -> FieldAnswer | None:
    metrics = classify(question)
    if metrics is None:
        return None
    lang = "kn" if language == "kn" else "en"
    now, s = _utc(now or datetime.now(timezone.utc)), get_settings()
    health = getattr(ctx, "node_health", {})
    readings = dict.fromkeys(health)
    # Only raw captured readings, never a merged photo timestamp or chat history.
    current = getattr(ctx, "node_readings", []) or ([ctx.latest_reading] if ctx.latest_reading is not None else [])
    readings.update((str(getattr(r, "node_id", "")), r) for r in current)
    observations, analysis, uncertain = [], [], False
    if "soil_temperature" in metrics:
        uncertain = True
        analysis.append("ಮಣ್ಣಿನ ತಾಪಮಾನವನ್ನು ಈ ಸಂವೇದಕ ಅಳೆಯುವುದಿಲ್ಲ." if lang == "kn" else "This node measures air temperature, not soil temperature. A soil-temperature probe is needed to assess it.")
    for metric in metrics:
        if metric in _METRICS:
            observed, conclusions, gap = _render_metric(metric, readings, health, now, s, lang)
            observations.extend(observed)
            analysis.extend(conclusions)
            uncertain |= gap
    if "health" in metrics:
        uncertain = True
        analysis.append("Gage ಚಿತ್ರಗಳನ್ನು ವಿಶ್ಲೇಷಿಸುವುದಿಲ್ಲ. ಸಂವೇದಕಗಳಿಂದ ರೋಗ ಅಥವಾ ಕೀಟವನ್ನು ಖಚಿತಪಡಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ. ಎಲೆಗಳ ಬಣ್ಣ, ಕಲೆ, ಹಾನಿ ಮತ್ತು ಇತರ ಲಕ್ಷಣಗಳನ್ನು ವಿವರಿಸಿ; ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರಿಂದ ಪರಿಶೀಲಿಸಿ." if lang == "kn" else "Gage does not analyse crop photos. Sensor readings alone cannot confirm or rule out disease, pests, or a healthy crop. Describe leaf colour, spots, insect damage and other symptoms, and have the crop checked in person by a local agricultural expert.")
    evidence = "\n".join(observations)
    if lang == "kn":
        final = "ಮಾಪನ:\n" + (evidence or "ರೋಗ ನಿರ್ಣಯಕ್ಕೆ ದೃಶ್ಯ ಸಾಕ್ಷ್ಯ ಇಲ್ಲ.") + "\n\nವಿಶ್ಲೇಷಣೆ:\n" + "\n".join(analysis) + "\n\nವಿಶ್ವಾಸ: " + ("ಕಡಿಮೆ — ಸಾಕ್ಷ್ಯ ಅಪೂರ್ಣ." if uncertain else "ಮಧ್ಯಮ — ಸಂವೇದಕ ಮಾಪನ ಮತ್ತು ನಿಯಮ ಆಧಾರಿತ.")
    else:
        final = "Observation:\n" + (evidence or ("No soil-temperature measurement is available." if "soil_temperature" in metrics else "No verified visual disease assessment is available.")) + "\n\nAnalysis:\n" + "\n".join(analysis) + "\n\nConfidence: " + ("Low (insufficient or conflicting evidence)." if uncertain else "Medium (measurement and configured threshold only).")
    return FieldAnswer(final, evidence)
