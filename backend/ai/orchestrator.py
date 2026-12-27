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
import re
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.ai import claim_check, field_advice, knowledge, prompt_builder, refusal, service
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
    answer: str             # verified general answer or deterministic field advice
    claims: list[str] = field(default_factory=list)
    fact_check_note: str = ""       # one soft line for the farmer when the check flagged something
    qa_review: str = ""             # the full QA caveat: answer-trace log only, never the farmer
    fact_check: str = "checked"     # checked | unavailable | skipped
    fact_check_seconds: float = 0.0
    groq_calls: list[dict] = field(default_factory=list)
    provider: str = ""              # the answer engine that produced raw_answer
    answer_seconds: float = 0.0     # time spent in the answer engine
    retry: dict | None = None       # v10 refusal retry with the other rewrite's context, if any
    withheld: bool = False          # unsafe/unverified generation never returned by the public API


class AIOrchestrator:
    @staticmethod
    def answer(db: Session, farm: Farm, question: str, provider: str | None = None) -> AnswerResult:
        """`provider`: groq | sarvam_finetuned, default LLM_PROVIDER. Both engines
        get the same retrieval, local checks and fact-check note; only the prompt
        shape differs (the fine-tuned model was trained on the compact one)."""
        import time

        from backend.ai import groq_client

        engine = (provider or service.default_engine()).lower()
        calls_before = groq_client.last_seq()
        language = service.detect_language(question)
        # Current field questions are answered before loading any model or
        # retrieving references. Provider downtime cannot force a guess.
        if field_advice.classify(question) is not None:
            ctx = farm_context.build(db, farm)
            start = time.perf_counter()
            field = field_advice.answer(ctx, question, language)
            _save(db, farm, question, field.answer, language)
            elapsed = round(time.perf_counter() - start, 3)
            logger.info("field-rule answer farm=%s language=%s", farm.id, language)
            return AnswerResult(question=question, language=language, retrieval_queries=[], docs=[],
                                context=field.evidence, raw_answer=field.answer, unsupported=[], answer=field.answer,
                                provider="Gage field rules", fact_check="deterministic", answer_seconds=elapsed)
        # General knowledge never sees stale/conflicting readings or previous
        # generated answers: it cannot infer an actual field condition from them.
        llm = service.get_llm(engine)
        retrieval = knowledge.retrieve(question, k=get_settings().retrieval_top_k)

        model_question = question
        sensor = None
        if llm.prompt_style == "compact":
            fmt = getattr(llm, "context_format", "plain")
            context, model_question = prompt_builder.build_compact(retrieval.docs, question, fmt)
        else:
            context = prompt_builder.build_knowledge(retrieval.docs, question)

        # LLMError propagates: nothing is saved, the router reports the failure.
        t_answer = time.perf_counter()
        raw = service.complete(model_question, context, language, engine)
        docs_used = retrieval.docs
        retry = None
        if getattr(llm, "context_format", "plain") == "numbered" and refusal.is_refusal(raw):
            raw, context, docs_used, retry = _retry_with_other_rewrite(
                retrieval, raw, context, model_question, question, language, engine, sensor)
        answer_seconds = round(time.perf_counter() - t_answer, 2)
        # Enforce the grounding verdict and validate only actual input chunks.
        if getattr(llm, "context_format", "plain") == "numbered":
            docs_used = [knowledge.KnowledgeDoc(d.title, d.text[:prompt_builder.V10_MAX_CHUNK_CHARS],
                                               d.source, d.score, d.via)
                         for d in docs_used[:prompt_builder.V10_MAX_CHUNKS]]
        sources, readings, knowledge_text = prompt_builder.check_sources(None, docs_used, question)
        checked = claim_check.check(
            raw, prompt_builder.build_check_context(None, docs_used, question, raw), language,
            sources=sources, readings=readings, knowledge=knowledge_text)
        # Refusals can contain invented advice too, so flags always win. When
        # external checking fails, local checks alone do not certify generation.
        personal_claim = _claims_current_field(raw)
        if personal_claim:
            logger.warning("general answer asserted unverified current field status")
        withheld = bool(checked.unsupported) or checked.status != "checked" or not checked.checked or personal_claim
        final = _unverified_answer(language) if withheld else checked.answer
        note = ""
        _save(db, farm, question, final, language)

        result = AnswerResult(
            question=question, language=language, retrieval_queries=retrieval.queries,
            docs=docs_used, context=context, raw_answer=raw,
            unsupported=checked.unsupported, answer=final, claims=checked.checked,
            fact_check_note=note, qa_review=checked.review, fact_check=checked.status, fact_check_seconds=checked.seconds,
            groq_calls=groq_client.calls_since(calls_before),
            provider=engine if not withheld else "Gage verification guard", answer_seconds=answer_seconds, retry=retry, withheld=withheld,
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
            "unsupported": checked.unsupported, "final_answer": final, "withheld": withheld,
            "qa_review": checked.review, "fact_check_note": note,
            "fact_check": checked.status, "fact_check_seconds": checked.seconds,
            "groq_calls": result.groq_calls, "refusal_retry": retry,
        }, ensure_ascii=False))
        return result


# A general answer may recommend checking the farmer's field, but it may not
# assert that the actual field/crop has some condition. Check this independently
# of model validation: a generic threshold in a document is not live evidence.
_CURRENT_FIELD_ASSERTION = re.compile(
    r"\b(?:your|the farmer's|this) (?:field|soil|crop|plants?|sensor(?: readings?)?|soil moisture|temperature|humidity)"
    r"(?:\s+readings?)?\s+(?:is|are|has|have|shows?|reads?|appears?|looks?|indicates?)\b"
    r"|\b(?:your|the farmer's) (?:current|latest) (?:reading|soil moisture|temperature|humidity)\b"
    r"|ನಿಮ್ಮ (?:ಮಣ್ಣು|ಬೆಳೆ|ತೇವಾಂಶ|ತಾಪಮಾನ|ಆರ್ದ್ರತೆ).{0,30}(?:ಇದೆ|ಇವೆ|ಆಗಿದೆ)", re.I)


def _claims_current_field(answer: str) -> bool:
    for match in _CURRENT_FIELD_ASSERTION.finditer(answer):
        # “If your soil is dry” is a conditional general recommendation, not a
        # claim that the farmer's particular soil is actually dry.
        prefix = answer[max(0, match.start() - 12):match.start()]
        if not re.search(r"\b(?:if|when)\s*$", prefix, flags=re.I):
            return True
    return False


def _save(db, farm, question: str, answer: str, language: str) -> None:
    db.add(Conversation(farm_id=farm.id, farmer_id=farm.farmer_id,
                        question=question, answer=answer, language=language))
    db.commit()


def _unverified_answer(language: str) -> str:
    if language == "kn":
        return ("ಈ ಉತ್ತರವನ್ನು Gage ಉಲ್ಲೇಖಗಳಿಂದ ವಿಶ್ವಾಸಾರ್ಹವಾಗಿ ಪರಿಶೀಲಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. "
                "ಊಹೆಯನ್ನು ಸಲಹೆಯಾಗಿ ನೀಡುವುದಿಲ್ಲ. ದಯವಿಟ್ಟು ಪ್ರಶ್ನೆಯನ್ನು ಇನ್ನಷ್ಟು ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿ ಅಥವಾ "
                "ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.")
    return ("I could not verify an answer against Gage's reference material, so I won't present "
            "unverified advice as fact. Please ask a more specific question or consult your local KVK/agriculture officer.")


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
