"""Check the outside services Gage needs: TLS, query rewriting (Sarvam and Groq), speech.

    python scripts/check_services.py
Uses Gage's own functions with the settings in .env and the server's TLS setup (truststore). Speech is a round trip: Sarvam
text-to-speech, then Sarvam speech-to-text on that audio. Writes
test_runs/services_check.json. Prints no keys.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

QUESTIONS = ["ಪ್ರತಿ irrigation ಗೆ ಎಷ್ಟು cm water ಹಾಕ್ಬೇಕು?", "Prathi irrigation ge eshtu cm neeru hakbeku."]
SPOKEN = "ಪ್ರತಿ ನೀರಾವರಿಗೆ ಸುಮಾರು ಏಳರಿಂದ ಎಂಟು ಸೆಂಟಿಮೀಟರ್ ನೀರು ಹಾಕಿ."


def run(name, fn):
    t = time.time()
    try:
        out = fn()
        return {"ok": True, "seconds": round(time.time() - t, 2), "result": out}
    except Exception as exc:
        return {"ok": False, "seconds": round(time.time() - t, 2), "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def main():
    import httpx

    # certifi alone (NOT how Gage runs): fails while antivirus HTTPS scanning re-signs traffic.
    res = {"tls_certifi_only": {}}
    for u in ("https://api.groq.com/openai/v1/models", "https://api.sarvam.ai/"):
        res["tls_certifi_only"][u] = run(u, lambda u=u: httpx.get(u, timeout=20).status_code)
    # What the server does at startup (backend/main.py): trust the Windows certificate store.
    import truststore

    truststore.inject_into_ssl()
    from backend.ai import knowledge, service

    res["tls_windows_store"] = {u: run(u, lambda u=u: httpx.get(u, timeout=20).status_code)
                                for u in ("https://api.groq.com/openai/v1/models", "https://api.sarvam.ai/")}
    res["rewrite"] = {q: {"sarvam": run("sarvam", lambda q=q: knowledge._sarvam_english(q)),
                          "groq": run("groq", lambda q=q: knowledge._groq_english(q))} for q in QUESTIONS}
    tts = run("tts", lambda: service.synthesize(SPOKEN, "kn"))
    res["speech"] = {"text": SPOKEN, "tts": {k: (len(v) if k == "result" else v) for k, v in tts.items()}}
    if tts["ok"]:
        res["speech"]["stt"] = run("stt", lambda: service.transcribe(tts["result"], "kn"))
    (ROOT / "test_runs/services_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                                         encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
