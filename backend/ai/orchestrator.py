"""AI Orchestrator — the single entry point for answering a farmer's question.

Routers call `AIOrchestrator.answer(...)` and nothing else. The orchestrator:
  1. builds the Farm Context (services/farm_context)
  2. retrieves knowledge (ai/knowledge; translates Kannada questions first)
  3. builds the prompt the active model expects (ai/prompt_builder)
  4. calls the LLM (ai/service.complete) — raises LLMError on failure
  5. checks specific claims against the context it gave the model (ai/claim_check)
  6. persists the conversation turn (chat memory) — only real answers
  7. returns an AnswerResult with every intermediate step, for audit

It is blocking (model inference, HTTP to Sarvam): routers run it in a threadpool.
"""
import json
import logging
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.ai import claim_check, knowledge, prompt_builder, refusal, service
from backend.config import get_settings
from backend.models import Conversation, Farm
from backend.services import farm_context

logger = logging.getLogger("gage.orchestrator")


@dataclass
class AnswerResult:
    question: str
    language: str
    retrieval_queries: list[str]
    docs: list[knowledge.KnowledgeDoc]
    context: str            # exactly what the model was given
    raw_answer: str         # the model's own text
    unsupported: list[str]  # specific claims not found in the context
    answer: str             # what the farmer receives: the model's answer, no QA text
    claims: list[str] = field(default_factory=list)
    fact_check_note: str = ""       # one soft line for the farmer when the check flagged something
    qa_review: str = ""             # the full QA caveat: answer-trace log only, never the farmer
    fact_check: str = "checked"     # checked | unavailable | skipped
    fact_check_seconds: float = 0.0
    groq_calls: list[dict] = field(default_factory=list)
    provider: str = ""              # the answer engine that produced raw_answer
    answer_seconds: float = 0.0     # time spent in the answer engine
    retry: dict | None = None       # v10 refusal retry with the other rewrite's context, if any


class AIOrchestrator:
    @staticmethod
    def answer(db: Session, farm: Farm, question: str, provider: str | None = None) -> AnswerResult:
        """`provider`: groq | sarvam_finetuned, default LLM_PROVIDER. Both engines
        get the same retrieval, local checks and fact-check note; only the prompt
        shape differs (the fine-tuned model was trained on the compact one)."""
        import time

        from backend.ai import groq_client

        engine = (provider or service.default_engine()).lower()
        llm = service.get_llm(engine)   # LLMUnavailable here, before any work
        calls_before = groq_client.last_seq()
        language = service.detect_language(question)
        ctx = farm_context.build(db, farm)
        retrieval = knowledge.retrieve(question, k=get_settings().retrieval_top_k)

        # What the model sees as the farmer's turn. The compact (fine-tuned) prompt
        # is knowledge + the farmer's question only; no sensor readings.
        model_question = question
        sensor = None
        if llm.prompt_style == "compact":
            fmt = getattr(llm, "context_format", "plain")
            if fmt == "numbered":       # v10: the latest real reading, if at most 6 hours old,
                if not prompt_builder.wants_sensor(question):   # for questions about the own field
                    logger.info("v10 sensor chunk: skipped (not a question about the field now)")
                else:
                    sensor = prompt_builder.sensor_chunk(ctx.latest_reading)
                    logger.info("v10 sensor chunk: %s", "included" if sensor else "skipped (no reading in "
                                f"the last {prompt_builder.SENSOR_MAX_AGE_HOURS} hours)")
            context, model_question = prompt_builder.build_compact(retrieval.docs, question, fmt, sensor)
        else:
            context = prompt_builder.build(ctx, retrieval.docs, question)

        # LLMError propagates: nothing is saved, the router reports the failure.
        t_answer = time.perf_counter()
        raw = service.complete(model_question, context, language, engine)
        docs_used = retrieval.docs
        retry = None
        if getattr(llm, "context_format", "plain") == "numbered" and refusal.is_refusal(raw):
            raw, context, docs_used, retry = _retry_with_other_rewrite(
                retrieval, raw, context, model_question, question, language, engine, sensor)
        answer_seconds = round(time.perf_counter() - t_answer, 2)
        # Checked against two chunks (those the answer uses most) + farm data.
        # Local checks see every retrieved chunk, the question and the readings.
        sources, readings, knowledge_text = prompt_builder.check_sources(ctx, docs_used, question)
        checked = claim_check.check(
            raw, prompt_builder.build_check_context(ctx, docs_used, question, raw), language,
            sources=sources, readings=readings, knowledge=knowledge_text)
        # A refusal makes no claims to warn about ("ask your KVK" is not advice to doubt).
        note = "" if refusal.is_refusal(raw) else checked.note

        db.add(Conversation(
            farm_id=farm.id, farmer_id=farm.farmer_id,
            question=question, answer=checked.answer, language=language,
        ))
        db.commit()

        result = AnswerResult(
            question=question, language=language, retrieval_queries=retrieval.queries,
            docs=docs_used, context=context, raw_answer=raw,
            unsupported=checked.unsupported, answer=checked.answer, claims=checked.checked,
            fact_check_note=note, qa_review=checked.review, fact_check=checked.status, fact_check_seconds=checked.seconds,
            groq_calls=groq_client.calls_since(calls_before),
            provider=engine, answer_seconds=answer_seconds, retry=retry,
        )
        logger.info("answer trace %s", json.dumps({
            "farm": farm.id, "provider": engine, "answer_seconds": answer_seconds,
            "language": language, "question": question,
            "retrieval_queries": retrieval.queries,
            "model_input": {"context": context, "farmer": model_question},
            "retrieval_methods": retrieval.methods,
            "retrieval_best_by_method": retrieval.best_by_method,
            "retrieved": [{"source": d.source, "section": d.title, "score": d.score, "via": d.via}
                          for d in retrieval.docs],
            "raw_answer": raw, "claims": checked.checked,
            "unsupported": checked.unsupported, "final_answer": checked.answer,
            "qa_review": checked.review, "fact_check_note": note,
            "fact_check": checked.status, "fact_check_seconds": checked.seconds,
            "groq_calls": result.groq_calls, "refusal_retry": retry,
        }, ensure_ascii=False))
        return result


def _retry_with_other_rewrite(retrieval, raw: str, context: str, model_question: str, question: str,
                              language: str, engine: str, sensor: str | None = None):
    """v10 refused: answer once more from the chunks found by the OTHER query rewrite
    (Sarvam if the first context came mostly from Groq's rewrite, and the reverse; if it
    came from the question as written, the rewrite that scored higher). Keep the retry's
    answer only if it does not refuse too. Returns (raw, context, docs, retry info)."""
    import time

    used = retrieval.docs[:prompt_builder.V10_MAX_CHUNKS]
    vias = [d.via for d in used]
    first = max(set(vias), key=vias.count) if vias else "original"
    if first in ("groq", "sarvam"):
        other = "sarvam" if first == "groq" else "groq"
    else:
        other = max(("sarvam", "groq"), key=lambda m: retrieval.best_by_method.get(m, -1.0))
    info = {"first_rewrite": first, "retry_rewrite": other, "first_answer": raw}
    alt = retrieval.docs_for(other)
    if not alt:
        info["outcome"] = "not retried: the other rewrite found no chunks"
    elif [(d.source, d.title) for d in alt] == [(d.source, d.title) for d in used]:
        info["outcome"] = "not retried: the other rewrite found the same chunks"
    else:
        alt_context, _ = prompt_builder.build_compact(alt, question, "numbered", sensor)
        t = time.perf_counter()
        raw2 = service.complete(model_question, alt_context, language, engine)
        info.update(retry_answer=raw2, retry_seconds=round(time.perf_counter() - t, 2),
                    retry_sources=[d.source for d in alt[:prompt_builder.V10_MAX_CHUNKS]])
        if refusal.is_refusal(raw2):
            info["outcome"] = "refused again: first refusal kept"
        else:
            info["outcome"] = "answered on retry"
            logger.info("v10 refusal retry (%s -> %s): answered", first, other)
            return raw2, alt_context, alt, info
    logger.info("v10 refusal retry (%s -> %s): %s", first, other, info["outcome"])
    return raw, context, retrieval.docs, info
