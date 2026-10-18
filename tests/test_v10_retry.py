"""v10 refusal retry (backend/ai/orchestrator._retry_with_other_rewrite), with a fake model.

    python -m pytest tests/test_v10_retry.py -q
No GPU, no network: service.complete is replaced by a function that refuses or answers
depending on which chunks it was given.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.ai import orchestrator, service  # noqa: E402
from backend.ai.knowledge import KnowledgeDoc, Retrieval  # noqa: E402

REFUSAL = "Anna, sigida maahiti nalli idakke uttara illa. KVK ge kelidre sari."
ANSWER = "Prati irrigation ge 7-8 cm neeru haaki."


def doc(name, via):
    return KnowledgeDoc(title=f"{name} title", text=f"{name} text", source=f"{name}.md", score=0.9, via=via)


def retrieval(first_via="groq", other_hits=True, same=False):
    groq = [doc("land_prep", "groq"), doc("irr_a", "groq"), doc("irr_b", "groq")]
    sarvam = [doc("land_prep", "sarvam"), doc("irr_a", "sarvam"), doc("irr_b", "sarvam")] if same else \
        [doc("irr_depth", "sarvam"), doc("irr_a", "sarvam")]
    first = groq if first_via == "groq" else sarvam
    return Retrieval(docs=first, queries=["q"], methods={"original": "q", "groq": "g", "sarvam": "s"},
                     best_by_method={"original": 0.83, "groq": 0.93, "sarvam": 0.85},
                     hits_by_method={"groq": groq, "sarvam": sarvam if other_hits else []}, k=3)


@pytest.fixture
def model(monkeypatch):
    calls = []

    def complete(question, context, language, engine):
        calls.append(context)
        return ANSWER if "irr_depth" in context else REFUSAL
    monkeypatch.setattr(service, "complete", complete)
    return calls


def run(r):
    return orchestrator._retry_with_other_rewrite(r, REFUSAL, "first context", "q?", "q?", "kn", "sarvam_finetuned")


def test_groq_context_refused_then_sarvam_context_answers(model):
    raw, ctx, docs, info = run(retrieval("groq"))
    assert raw == ANSWER and "[1] irr_depth title" in ctx and docs[0].source == "irr_depth.md"
    assert info["first_rewrite"] == "groq" and info["retry_rewrite"] == "sarvam"
    assert info["outcome"] == "answered on retry" and len(model) == 1


def test_refused_again_keeps_the_first_refusal(model, monkeypatch):
    monkeypatch.setattr(service, "complete", lambda *a: REFUSAL)
    raw, ctx, docs, info = run(retrieval("groq"))
    assert raw == REFUSAL and ctx == "first context" and info["outcome"].startswith("refused again")


def test_sarvam_first_retries_with_groq(model):
    raw, _, _, info = run(retrieval("sarvam"))
    assert info["first_rewrite"] == "sarvam" and info["retry_rewrite"] == "groq"
    assert raw == REFUSAL                 # the groq chunks don't hold the answer in this fake


def test_no_other_chunks_no_retry(model):
    raw, _, _, info = run(retrieval("groq", other_hits=False))
    assert raw == REFUSAL and info["outcome"].startswith("not retried") and model == []


def test_same_chunks_no_retry(model):
    raw, _, _, info = run(retrieval("groq", same=True))
    assert info["outcome"] == "not retried: the other rewrite found the same chunks" and model == []
