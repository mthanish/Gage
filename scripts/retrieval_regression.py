"""Retrieval-only regression check: no Sarvam calls, no model.

    python scripts/retrieval_regression.py test_runs/retrieval_regression.json

The acceptance questions (Q11 is "Naanu irrigation madbeka?"), the three 2026-10-19
crop-status false refusals and an insurance question, retrieved three ways:
  pre      the Groq rewrite prompt and Sarvam path as before ff15728 (no sugarcane anchor)
  ff15728  ff15728's longer Groq rewrite prompt + the anchor (broke the irrigation question)
  fixed    the current code (pre's Groq prompt + the anchor on the Sarvam translation)
Sarvam translations are replayed from test_runs/false_refusal_anchor_ab.json (recorded
2026-10-19), so no Sarvam credits are used; Groq rewrites are live (temperature 0).
Reports the expected document in the top k (acceptance's check) and the top 3 chunks
v10 actually sees.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

FF15728_REWRITE = (
    "You turn a sugarcane farmer's question into a short English search query for "
    "an agricultural knowledge base. The question may be in English, Kannada script, "
    "or Kannada written in Latin letters (Kanglish); words like anna, sir, nodi, heli, "
    "madi, yaake, yavaga, eshtu are conversational Kannada, not crop terms. Keep "
    "domain terms (crop stage, pest, disease, nutrient, organisation names such as "
    "IISR or ICAR). The farmer's crop is sugarcane: 'my crop', bele, kabbu and ಬೆಳೆ mean "
    "their sugarcane. Keep the question's meaning; never turn it into a different "
    "question. A question about how the crop is doing (hegide, ಹೇಗಿದೆ, how is my crop) "
    "asks about its health: search for sugarcane crop health, disease, pest and nutrient "
    "deficiency symptoms. 'Is there any disease / pest' (ide na, idya, ಇದೆಯಾ) asks how to "
    "tell: search for sugarcane disease (or pest) symptoms and identification. "
    "Keep every number and unit exactly as written (for example 7-8 cm, "
    "mm, kg, ha, ppm, t/ha, percent); never convert units. Reply with only the query, "
    "at most 15 words, no quotes."
)
EXTRA = [
    ("N1", "Nanna crop hegide?", ["diseases/", "pests/", "nutrient_deficiency/"]),
    ("N2", "Yavudadru disease ide na?", ["diseases/"]),
    ("N3", "ನನ್ನ ಬೆಳೆ ಹೇಗಿದೆ?", ["diseases/", "pests/", "nutrient_deficiency/"]),
    ("I1", "Bele vime yojane yavudu ide? PMFBY bagge heli", ["insurance/"]),
]   # "Naanu irrigation madbeka?" is acceptance Q11 (was R1 here)
# Sarvam's translation of Q11, recorded in test_runs/irrigation_madbeka_debug.json
EXTRA_TRANSLATIONS = {"Naanu irrigation madbeka?": "Should I do irrigation?"}


def main(out_path: str) -> int:
    from acceptance import QUESTIONS

    from backend.ai import groq_client, knowledge
    from backend.ai import query_translation as qt
    from backend.config import get_settings

    recorded = {r["q"]: r["off"]["sarvam_query"] for r in
                json.load(open("test_runs/false_refusal_anchor_ab.json", encoding="utf-8"))}
    recorded.update(EXTRA_TRANSLATIONS)

    def replay(text):
        if recorded.get(text):
            return recorded[text]
        raise RuntimeError("no recorded Sarvam translation (not calling Sarvam)")
    qt.kannada_to_english = replay
    qt.romanized_kannada_to_english = replay

    fixed_prompt, anchor = groq_client._REWRITE_SYSTEM, knowledge.anchor_sugarcane
    modes = {"pre": (fixed_prompt, lambda t: t), "ff15728": (FF15728_REWRITE, anchor),
             "fixed": (fixed_prompt, anchor)}
    real_rewrite, rewrites = groq_client.rewrite_query, {}

    def cached_rewrite(question):
        """Each distinct (prompt, question) once; paced, and a budget skip waits out
        Groq's 60 s token window and tries once more, so every row gets its rewrite."""
        key = (groq_client._REWRITE_SYSTEM, question)
        if key not in rewrites:
            time.sleep(4.0)
            try:
                rewrites[key] = real_rewrite(question)
            except groq_client.GroqSkipped:
                time.sleep(65.0)
                rewrites[key] = real_rewrite(question)
        return rewrites[key]
    groq_client.rewrite_query = cached_rewrite

    knowledge.warm_up()
    k = get_settings().retrieval_top_k
    items = [(x["id"], x["q"], x["doc"]) for x in QUESTIONS] + EXTRA
    rows, failures = [], []
    for qid, q, doc in items:
        row = {"id": qid, "question": q, "expected": doc}
        for mode, (prompt, anc) in modes.items():
            groq_client._REWRITE_SYSTEM, knowledge.anchor_sugarcane = prompt, anc
            r = knowledge.retrieve(q, k=k)
            srcs = [d.source for d in r.docs]
            row[mode] = {"queries": r.methods,
                         "groq_used": "groq" in r.methods or r.best_by_method.get("original", 0) >=
                         get_settings().retrieval_direct_trigger,
                         "top_k": [f"{d.score:.4f} [{d.via}] {d.source} | {d.title.split(' — ')[-1]}" for d in r.docs],
                         "v10_top3": [(d.source, d.title) for d in r.docs[:3]],
                         "doc_ok": (not doc) or any(s.startswith(e) for s in srcs for e in doc)}
        groq_client._REWRITE_SYSTEM, knowledge.anchor_sugarcane = fixed_prompt, anchor
        row["fixed_same_top3_as_pre"] = row["fixed"]["v10_top3"] == row["pre"]["v10_top3"]
        rows.append(row)
        p, f, b = row["pre"], row["fixed"], row["ff15728"]
        print(f"{qid:4s} doc_ok pre/ff15728/fixed: {p['doc_ok']!s:5s} {b['doc_ok']!s:5s} {f['doc_ok']!s:5s} "
              f"| v10 top-3 same as pre: {row['fixed_same_top3_as_pre']!s:5s} | groq: {f['queries'].get('groq')!r}",
              flush=True)
        if not f["doc_ok"] and p["doc_ok"]:
            failures.append(qid)
    json.dump({"rows": rows, "regressions_vs_pre": failures}, open(out_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("regressions vs pre:", failures or "none")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "test_runs/retrieval_regression.json"))
