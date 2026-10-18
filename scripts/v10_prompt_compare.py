"""Show the v9 and v10 prompts Gage builds for the same question, and check v10's rules.

    python scripts/v10_prompt_compare.py
CPU only (local retrieval and the base tokenizer). Writes test_runs/v10_prompt_compare.txt.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

QUESTION = "Ratoon crop nalli chlorosis yaake jaasti aaguttade yenu madbeku heli."


def main():
    from transformers import AutoTokenizer

    from backend.ai import knowledge, prompt_builder
    from backend.ai.providers.sarvam_llm import build_prompt
    from backend.config import get_settings

    r = knowledge.retrieve(QUESTION, k=get_settings().retrieval_top_k)
    v9_ctx, q = prompt_builder.build_compact(r.docs, QUESTION, "plain")
    v10_ctx, _ = prompt_builder.build_compact(r.docs, QUESTION, "numbered")
    v9, v10 = build_prompt(q, v9_ctx, "v9"), build_prompt(q, v10_ctx, "v10")
    tok = AutoTokenizer.from_pretrained("models/base/sarvam-1")
    ids9, ids10 = tok(v9)["input_ids"], tok(v10)["input_ids"]
    chunks = v10_ctx.split("\n\n[")
    checks = {
        "ends with '### Assistant' + one newline": v10.endswith("\n\n### Assistant\n") and not v10.endswith("\n\n\n"),
        "sections separated by one blank line": all(f"\n\n### {s}\n" in v10 for s in ("Context", "Farmer", "Assistant")),
        "chunks numbered from 1": [c.split("]")[0].lstrip("[") for c in chunks] == [str(i) for i in range(1, len(chunks) + 1)],
        "at most 3 chunks": len(chunks) <= 3,
        "chunk text at most 900 chars": all(len(d.text[:900]) <= 900 for d in r.docs[:3]),
        "one BOS token, first": ids10[0] == tok.bos_token_id and ids10.count(tok.bos_token_id) == 1,
    }
    out = [f"Question: {QUESTION}", f"Retrieved chunks: {len(r.docs)} ({', '.join(d.source for d in r.docs)})",
           f"Tokens: v9 {len(ids9)}, v10 {len(ids10)}", "",
           "v10 rule checks:"] + [f"  {'PASS' if v else 'FAIL'}  {k}" for k, v in checks.items()] + [
           "", "=" * 30 + " v9 prompt " + "=" * 30, v9, "=" * 30 + " v10 prompt " + "=" * 30, v10]
    p = ROOT / "test_runs/v10_prompt_compare.txt"
    p.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:12]))


if __name__ == "__main__":
    main()
