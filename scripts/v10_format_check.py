"""The v10 adapter answering in its own training format (SARVAM_PROMPT_FORMAT=v10).

    SARVAM_ADAPTER_PATH=./models/sarvam_agri_v10 SARVAM_PROMPT_FORMAT=v10 python scripts/v10_format_check.py
Loads the fine-tuned provider exactly as Gage does, builds the context with Gage's own
retrieval and prompt builder, and answers four acceptance questions. Writes
test_runs/v10_format_check.json. Not an acceptance run: no grading, no fact check.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

QUESTIONS = {
    "Q2": "Ratoon crop nalli chlorosis yaake jaasti aaguttade yenu madbeku heli.",
    "Q3": "Prathi irrigation ge eshtu cm neeru hakbeku.",
    "Q7": "Sir every time watering how much depth I give, any standard number?",
    "Q8": "What is the FRP for sugarcane this season and how soon must the mill pay?",
}


def main():
    from backend.ai import knowledge, prompt_builder
    from backend.ai.providers.sarvam_llm import SarvamFinetunedLLMProvider, build_prompt
    from backend.config import get_settings

    s = get_settings()
    t0 = time.time()
    llm = SarvamFinetunedLLMProvider()
    out = {"adapter": s.sarvam_adapter_path, "prompt_format": s.sarvam_prompt_format,
           "max_new_tokens": llm._max_new_tokens, "load_seconds": round(time.time() - t0, 1), "answers": {}}
    for qid, q in QUESTIONS.items():
        r = knowledge.retrieve(q, k=s.retrieval_top_k)
        context, model_q = prompt_builder.build_compact(r.docs, q, llm.context_format)
        ids = llm._tokenizer(build_prompt(model_q, context, s.sarvam_prompt_format))["input_ids"]
        t = time.time()
        ans = llm.answer(model_q, context, "kn")
        out["answers"][qid] = {"question": q, "chunks_in_prompt": [d.source for d in r.docs[:3]],
                               "prompt_tokens": len(ids), "bos_tokens": ids.count(llm._tokenizer.bos_token_id),
                               "seconds": round(time.time() - t, 1), "answer": ans}
        print(qid, out["answers"][qid]["seconds"], "s |", ans[:300].replace("\n", " "), flush=True)
    (ROOT / "test_runs/v10_format_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                          encoding="utf-8")


if __name__ == "__main__":
    main()
