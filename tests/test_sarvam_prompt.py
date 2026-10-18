"""Prompt formats of the fine-tuned Sarvam-1 adapters (SARVAM_PROMPT_FORMAT v9 | v10).

    python -m pytest tests/test_sarvam_prompt.py -q
No model, no GPU: the prompt text and the context layout only.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.ai import prompt_builder  # noqa: E402
from backend.ai.knowledge import KnowledgeDoc  # noqa: E402
from backend.ai.providers.sarvam_llm import FORMATS, SYSTEM_PROMPT, SYSTEM_PROMPT_V10, build_prompt  # noqa: E402

DOCS = [KnowledgeDoc(title=f"Doc {i} — Section {i}", text=f"Text of chunk {i}.", source=f"d{i}.md")
        for i in range(1, 5)]
Q = "Prathi irrigation ge eshtu cm neeru hakbeku?"

V10_EXPECTED = (
    "### System\n"
    "You are Gage, an AI assistant that provides accurate, practical agricultural advice in Kannada-English. "
    "Answer only from the context. Use only numbers that appear in the context. "
    "If the context does not contain the answer, say so.\n"
    "\n"
    "### Context\n"
    "[1] Doc 1 — Section 1\n"
    "Text of chunk 1.\n"
    "\n"
    "[2] Doc 2 — Section 2\n"
    "Text of chunk 2.\n"
    "\n"
    "[3] Doc 3 — Section 3\n"
    "Text of chunk 3.\n"
    "\n"
    "### Farmer\n"
    "Prathi irrigation ge eshtu cm neeru hakbeku?\n"
    "\n"
    "### Assistant\n"
)


def test_v10_prompt_character_for_character():
    ctx, q = prompt_builder.build_compact(DOCS, Q, "numbered")
    assert build_prompt(q, ctx, "v10") == V10_EXPECTED


def test_v10_keeps_at_most_three_chunks_of_at_most_900_chars():
    long = [KnowledgeDoc(title="T", text="x" * 1000, source="a.md")]
    ctx, _ = prompt_builder.build_compact(long + DOCS, Q, "numbered")
    assert ctx.count("\n\n[") == 2 and ctx.startswith("[1] T\n" + "x" * 900 + "\n\n[2]")


def test_v9_prompt_is_unchanged():
    # Exactly what Gage sent v9 before the v10 format existed.
    ctx, q = prompt_builder.build_compact(DOCS, Q)
    assert ctx == "Text of chunk 1.\n\nText of chunk 2.\n\nText of chunk 3.\n\nText of chunk 4."
    assert build_prompt(q, ctx) == (f"### System\n{SYSTEM_PROMPT}\n\n### Context\n{ctx}\n\n"
                                    f"### Farmer\n{Q}\n\n### Assistant\n")


def test_generation_settings_per_format():
    assert FORMATS["v10"]["max_new_tokens"] == 200 and FORMATS["v10"]["repetition_penalty"] is None
    assert FORMATS["v9"]["max_new_tokens"] is None and FORMATS["v9"]["repetition_penalty"] == 1.1
    assert SYSTEM_PROMPT_V10.startswith(SYSTEM_PROMPT)


def test_no_chunks():
    ctx, _ = prompt_builder.build_compact([], Q, "numbered")
    assert ctx == "No knowledge-base entry matched."


def test_default_format_is_v9():
    from backend.config import Settings

    assert Settings.model_fields["sarvam_prompt_format"].default == "v9"
