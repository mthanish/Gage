"""Retrieval with knowledge.anchor_sugarcane on vs off, Groq rewrite off (Sarvam + original only).

    python scripts/anchor_ab.py test_runs/false_refusal_anchor_ab.json
The ten acceptance questions, the three 2026-10-19 false refusals and an insurance question.
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)));os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import truststore; truststore.inject_into_ssl()
from backend.ai import knowledge, query_translation as qt
from backend.config import get_settings
from acceptance import QUESTIONS
knowledge.warm_up()
def no_groq(q): raise RuntimeError("off for this comparison")
knowledge._groq_english = no_groq
cache = {}
real_kn, real_rom = qt.kannada_to_english, qt.romanized_kannada_to_english
qt.kannada_to_english = lambda t: cache.setdefault(("kn", t), real_kn(t))
qt.romanized_kannada_to_english = lambda t: cache.setdefault(("rom", t), real_rom(t))
items = [(x["id"], x["q"], x["doc"]) for x in QUESTIONS] + [
    ("N1", "Nanna crop hegide?", ["diseases/", "pests/", "nutrient_deficiency/"]),
    ("N2", "Yavudadru disease ide na?", ["diseases/"]),
    ("N3", "ನನ್ನ ಬೆಳೆ ಹೇಗಿದೆ?", ["diseases/", "pests/", "nutrient_deficiency/"]),
    ("I1", "Bele vime yojane yavudu ide? PMFBY bagge heli", ["insurance/"])]
real_anchor = knowledge.anchor_sugarcane
k = get_settings().retrieval_top_k
rows = []
for i, q, doc in items:
    row = {"id": i, "q": q}
    for mode in ("off", "on"):
        knowledge.anchor_sugarcane = real_anchor if mode == "on" else (lambda t: t)
        r = knowledge.retrieve(q, k=k)
        srcs = [d.source for d in r.docs]
        row[mode] = {"sarvam_query": r.methods.get("sarvam"), "docs": srcs,
                     "ok": (not doc) or any(s.startswith(d) for s in srcs for d in doc)}
    rows.append(row)
    print(i, "| off ok", row["off"]["ok"], "| on ok", row["on"]["ok"], "|", row["on"]["sarvam_query"])
    if row["off"]["docs"] != row["on"]["docs"]:
        print("     off:", row["off"]["docs"]); print("     on: ", row["on"]["docs"])
json.dump(rows, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
