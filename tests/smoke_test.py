"""
Automated Test Suite for Universal Multilingual PDF Chat AI
Tests language & intent detection, ingestion, hybrid retrieval, original text preservation, and endpoints.

Run: python tests/smoke_test.py
"""
import io
import json
import os
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as app_module
from app import app, detect_language_and_intent, count_all_rounders_or_entities

client = app.test_client()
failures = []

def run_test(name, condition, details=""):
    if condition:
        print(f"[PASS] {name}")
    else:
        print(f"[FAIL] {name} - {details}")
        failures.append(name)

def test_language_and_intent_detection():
    print("\n--- Testing Language & Intent Detection ---")

    # 1. Gujlish summary
    res1 = detect_language_and_intent("aa pdf ma su 6")
    run_test(
        "Gujlish intent detection ('aa pdf ma su 6')",
        res1["query_language"] == "Gujlish" and res1["intent"] == "summary",
        f"got: {res1}"
    )

    # 2. Gujlish with original English preservation
    res2 = detect_language_and_intent("guj ma smjav pn original english ma aap")
    run_test(
        "Original English preservation request ('guj ma smjav pn original english ma aap')",
        res2["requires_original_text"] is True and "guj" in res2["response_language"].lower(),
        f"got: {res2}"
    )

    # 3. Verbatim original letter only
    res3 = detect_language_and_intent("original letter j aap plz")
    run_test(
        "Verbatim original text only ('original letter j aap plz')",
        res3["requires_original_text"] is True and res3["intent"] == "original_text",
        f"got: {res3}"
    )

    # 4. Hinglish short summary
    res4 = detect_language_and_intent("isko short m btao")
    run_test(
        "Hinglish short summary ('isko short m btao')",
        res4["query_language"] == "Hinglish" and res4["short_mode"] is True,
        f"got: {res4}"
    )

    # 5. Greeting + Gujlish question
    res5 = detect_language_and_intent("gm, aa pdf ma internship ketla time ni 6?")
    run_test(
        "Gen-Z greeting + Gujlish question ('gm, aa pdf...')",
        res5["is_greeting"] is True and res5["query_language"] == "Gujlish",
        f"got: {res5}"
    )

    # 6. Count question
    res6 = detect_language_and_intent("ketla all-rounder ch?")
    run_test(
        "Count intent ('ketla all-rounder ch?')",
        res6["intent"] == "count",
        f"got: {res6}"
    )

    # 7. Citation query
    res7 = detect_language_and_intent("aa answer kya thi avyo?")
    run_test(
        "Citation query ('aa answer kya thi avyo?')",
        res7["intent"] == "citation_query",
        f"got: {res7}"
    )

    # 8. Native Gujarati script
    res8 = detect_language_and_intent("આ પીડીએફ માં શું છે?")
    run_test(
        "Native Gujarati script ('આ પીડીએફ માં શું છે?')",
        res8["query_language"] == "Gujarati" and res8["query_script"] == "Gujarati",
        f"got: {res8}"
    )

    # 9. Native Hindi script
    res9 = detect_language_and_intent("इस दस्तावेज़ का सार क्या है?")
    run_test(
        "Native Hindi script ('इस दस्तावेज़ का सार क्या है?')",
        res9["query_language"] == "Hindi" and res9["query_script"] == "Devanagari",
        f"got: {res9}"
    )

    # 10. General Knowledge / Definition question
    res10 = detect_language_and_intent("what is pm")
    run_test(
        "GK definition query ('what is pm')",
        res10["intent"] == "gk_query",
        f"got: {res10}"
    )

    # 11. Important questions request
    res11 = detect_language_and_intent("gave a imp question of this pdf")
    run_test(
        "Important questions request ('gave a imp question of this pdf')",
        res11["intent"] == "important_questions",
        f"got: {res11}"
    )

    # 12. Mathematical questions and problem solving
    res12 = detect_language_and_intent("that as well the matimachical queaction to slove it")
    run_test(
        "Mathematical solve query ('that as well the matimachical queaction to slove it')",
        res12["intent"] == "math_solve",
        f"got: {res12}"
    )

def test_api_endpoints():
    print("\n--- Testing HTTP Endpoints ---")

    # GET /health
    r_health = client.get("/health")
    run_test("GET /health status 200", r_health.status_code == 200, r_health.data.decode())
    data_health = r_health.get_json()
    run_test("Health JSON contains ollama and pymupdf", "ollama" in data_health and "pymupdf_available" in data_health)

    # GET /info
    r_info = client.get("/info")
    run_test("GET /info status 200", r_info.status_code == 200)
    data_info = r_info.get_json()
    run_test("Info contains chat_model and embedding_model", "chat_model" in data_info and "embedding_model" in data_info)

    # GET /models
    r_models = client.get("/models")
    run_test("GET /models status 200", r_models.status_code == 200)
    data_models = r_models.get_json()
    run_test("Models response contains models list", "models" in data_models and "default" in data_models)
    run_test(
        "Models response includes Groq model",
        any(m.get("name", "").startswith("groq:") for m in data_models["models"]),
    )

    # GET /
    r_index = client.get("/")
    run_test("GET / serves index.html", r_index.status_code == 200 and b"PDF Chat AI" in r_index.data)

def test_groq_api_adapter():
    print("\n--- Testing Groq API Adapter ---")

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": "Groq response"}}]}

        @staticmethod
        def iter_lines():
            yield b'data: {"choices":[{"delta":{"content":"Streamed"}}]}'
            yield b"data: [DONE]"

        @staticmethod
        def close():
            pass

    original_post = app_module.requests.post
    original_api_key = app_module.GROQ_API_KEY
    original_prepare_context = app_module.prepare_chat_context
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse()

    try:
        app_module.GROQ_API_KEY = "test-key"
        app_module.requests.post = fake_post
        answer = app_module.chat_llm(
            [{"role": "user", "content": "hello"}],
            "groq:test-model",
            0.2,
            5,
        )
        run_test("Groq adapter returns completion text", answer == "Groq response")
        run_test(
            "Groq adapter uses bearer auth and selected model",
            captured.get("headers", {}).get("Authorization") == "Bearer test-key"
            and captured.get("json", {}).get("model") == "test-model"
            and captured.get("url", "").endswith("/chat/completions"),
        )
        app_module.prepare_chat_context = lambda *args: {
            "sources": [],
            "detected_language": "English",
            "response_language": "English",
            "intent": "question",
            "warnings": [],
            "is_direct": False,
            "messages_payload": [{"role": "user", "content": "hello"}],
        }
        events = list(app_module.stream_chat_pipeline(
            "hello", "groq_stream_test", [], model="groq:test-model"
        ))
        run_test(
            "Groq stream emits content and completion",
            any(e.get("type") == "chunk" and e.get("content") == "Streamed" for e in events)
            and any(e.get("type") == "done" for e in events),
        )
    finally:
        app_module.requests.post = original_post
        app_module.GROQ_API_KEY = original_api_key
        app_module.prepare_chat_context = original_prepare_context

def test_groq_model_discovery():
    print("\n--- Testing Groq Model Discovery ---")

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {"data": [
                {"id": "openai/gpt-oss-120b"},
                {"id": "openai/gpt-oss-safeguard-20b"},
                {"id": "whisper-large-v3"},
            ]}

    original_get = app_module.requests.get
    original_api_key = app_module.GROQ_API_KEY
    original_provider = app_module.CHAT_PROVIDER
    original_model = app_module.GROQ_MODEL
    try:
        app_module.GROQ_API_KEY = "test-key"
        app_module.CHAT_PROVIDER = "groq"
        app_module.GROQ_MODEL = "llama-3.3-70b-versatile"
        app_module.requests.get = lambda *args, **kwargs: FakeResponse()
        response = client.get("/models").get_json()
        groq_names = [m["name"] for m in response["models"] if m["name"].startswith("groq:")]
        run_test(
            "Groq default falls back to an account-available chat model",
            response["default"] == "groq:openai/gpt-oss-120b"
            and groq_names == ["groq:openai/gpt-oss-120b"],
        )
    finally:
        app_module.requests.get = original_get
        app_module.GROQ_API_KEY = original_api_key
        app_module.CHAT_PROVIDER = original_provider
        app_module.GROQ_MODEL = original_model

def test_document_ingestion_and_chat():
    print("\n--- Testing Ingestion & RAG Pipeline ---")

    sample_offer = ROOT / "sample_docs" / "SmitPatelOfferLetter.pdf"
    sample_squad = ROOT / "sample_docs" / "Naghoi_Black_XI_Squad_Report.pdf"

    if not sample_offer.exists() or not sample_squad.exists():
        print(f"[WARN] Sample docs missing at {ROOT / 'sample_docs'}, skipping upload tests.")
        return

    # Upload offer letter
    with open(sample_offer, "rb") as f:
        r_up = client.post("/upload", data={"file": (f, "SmitPatelOfferLetter.pdf")})
    run_test(
        "Upload offer letter is processed synchronously",
        r_up.status_code == 200
        and r_up.get_json().get("status") == "ready"
        and r_up.get_json().get("pages", 0) > 0,
    )
    doc_data = r_up.get_json().get("document", {})
    doc_id = doc_data.get("id")

    # Wait for indexing
    max_wait = 25
    indexed = False
    for _ in range(max_wait):
        r_st = client.get(f"/upload/status/{doc_id}")
        st = r_st.get_json()
        if st.get("status") in ("ready", "partial"):
            indexed = True
            break
        time.sleep(1)
    run_test("Document indexed within timeout", indexed)

    # Test Original Text Preservation
    print("\n--- Testing Verbatim Original Text Preservation ---")
    r_orig = client.post("/chat", json={
        "message": "original letter j aap plz",
        "session_id": "test_session_1"
    })
    run_test("Chat endpoint /chat returned 200", r_orig.status_code == 200)
    ans_orig = r_orig.get_json()
    answer_text = ans_orig.get("answer", "")
    run_test(
        "Verbatim text contains candidate name 'Smit Patel'",
        "smit patel" in answer_text.lower(),
        f"answer was: {answer_text[:200]}"
    )
    run_test(
        "Verbatim text contains company 'Apex Innovations'",
        "apex innovations" in answer_text.lower()
    )
    run_test(
        "Citations include SmitPatelOfferLetter.pdf",
        any("SmitPatelOfferLetter.pdf" in s.get("filename", "") for s in ans_orig.get("sources", []))
    )

    # Test Squad Count Logic
    print("\n--- Testing Entity Count Extraction ---")
    with open(sample_squad, "rb") as f2:
        r_up2 = client.post("/upload", data={"file": (f2, "Naghoi_Black_XI_Squad_Report.pdf")})
    doc_id2 = r_up2.get_json().get("document", {}).get("id")

    for _ in range(max_wait):
        r_st2 = client.get(f"/upload/status/{doc_id2}")
        if r_st2.get_json().get("status") in ("ready", "partial"):
            break
        time.sleep(1)

    with open(sample_squad.parent / "Naghoi_Black_XI_Squad_Report.pdf", "rb") as f_read:
        import pymupdf
        doc_sq = pymupdf.open(stream=f_read.read(), filetype="pdf")
        text_sq = "\n".join(p.get_text() for p in doc_sq)
        count_res = count_all_rounders_or_entities(text_sq, "ketla all-rounder ch?")
        run_test(
            "Squad count extractor identifies 3 All-rounders",
            count_res is not None and "3 All-rounders" in count_res,
            f"got: {count_res}"
        )

def main():
    print("=" * 60)
    print("  RUNNING SMOKE TEST SUITE FOR PDF CHAT RAG")
    print("=" * 60)

    test_language_and_intent_detection()
    test_api_endpoints()
    test_groq_api_adapter()
    test_groq_model_discovery()
    test_document_ingestion_and_chat()

    print("\n" + "=" * 60)
    if failures:
        print(f"FAILED TESTS ({len(failures)}):")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 60)
        sys.exit(0)

if __name__ == "__main__":
    main()
