"""The 2026-10-19 false-refusal questions end to end (AIOrchestrator, default engine) on a COPY of the DB.

    python scripts/false_refusal_check.py test_runs/false_refusal_after.json [question ...]
Prints the rewritten queries, retrieved chunks, the model answer, what the farmer sees and the QA flags.
"""
import json, os, shutil, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
tmp = tempfile.mkdtemp(prefix="gage_diag_")
shutil.copy("storage/observations.db", os.path.join(tmp, "o.db"))
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(tmp, "o.db").replace("\\", "/")
import truststore; truststore.inject_into_ssl()
from backend.database import SessionLocal
from backend.models import Farm, Farmer
from backend.ai import knowledge, prompt_builder, refusal
from backend.ai.orchestrator import AIOrchestrator
knowledge.warm_up()
QS = sys.argv[2:] or ["Nanna crop hegide?", "Yavudadru disease ide na?", "ನನ್ನ ಬೆಳೆ ಹೇಗಿದೆ?"]
db = SessionLocal()
farm = db.query(Farm).join(Farmer).filter(Farmer.phone == "9999999999").first()
out = []
for q in QS:
    r = AIOrchestrator.answer(db, farm, q)
    rec = {"question": q, "wants_sensor": prompt_builder.wants_sensor(q),
           "queries": r.retrieval_queries,
           "chunks": [f"{d.score:.4f} [{d.via}] {d.source} | {d.title}" for d in r.docs],
           "refused": refusal.is_refusal(r.raw_answer), "raw_answer": r.raw_answer,
           "farmer_answer": r.answer, "unsupported": r.unsupported, "fact_check": r.fact_check,
           "retry": (r.retry or {}).get("outcome")}
    for k in ("fact_check_note",):
        if hasattr(r, k): rec[k] = getattr(r, k)
    out.append(rec)
    print(json.dumps(rec, ensure_ascii=False, indent=1), flush=True)
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
