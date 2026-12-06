"""Unit and integration tests for CareLens Healthcare RAG and Evals."""

from __future__ import annotations

from backend.evals import (
    clear_live_evals,
    evaluate_live_enquiry,
    load_eval_dataset,
    load_live_evals,
    record_live_eval,
    run_eval_suite,
)
from backend.main import get_eval_dataset, get_live_evals, health, list_documents, serve_index
from backend.rag import HealthcareRAG, normalize_pdf_pua


def test_kb_loading_and_chunking():
    rag = HealthcareRAG(api_key="", use_gemini_embeddings=False)
    assert len(rag.documents) >= 5
    assert len(rag.chunks) >= 10
    doc_ids = {d["doc_id"] for d in rag.documents}
    assert "hypertension_guidelines.md" in doc_ids
    assert "type2_diabetes_management.md" in doc_ids


def test_fast_retrieval_evals():
    rag = HealthcareRAG(api_key="", use_gemini_embeddings=False)
    dataset = load_eval_dataset()
    report = run_eval_suite(rag, dataset=dataset, top_k=4, mode="fast", save_report=False)
    summary = report["summary"]
    assert summary["hit_at_k"] >= 0.85
    assert summary["context_fact_recall"] >= 0.80


def test_abstention_and_citation_detection():
    assert HealthcareRAG.detect_abstention(
        "Insufficient evidence in the provided medical knowledge base to answer this question."
    )
    assert not HealthcareRAG.detect_abstention(
        "Stage 1 hypertension is 130-139 mmHg [Source: hypertension_guidelines.md | Blood Pressure Categories]."
    )
    rag = HealthcareRAG(api_key="", use_gemini_embeddings=False)
    chunks = rag.retrieve("Rule of 15 hypoglycemia", top_k=2)
    citations = HealthcareRAG.extract_citations(
        "Give 15 grams carbs [Source: type2_diabetes_management.md | Hypoglycemia Recognition and Rule of 15].",
        chunks,
    )
    assert citations[0]["doc_id"] == "type2_diabetes_management.md"


def test_fastapi_endpoints():
    import backend.main as main_mod

    main_mod.rag_engine = HealthcareRAG(api_key="", use_gemini_embeddings=False)
    health_res = health()
    assert health_res["status"] == "ok"
    assert health_res["documents_count"] >= 5

    docs_res = list_documents()
    assert len(docs_res["documents"]) >= 5

    index_res = serve_index()
    assert index_res.path.endswith("index.html")

    eval_ds_res = get_eval_dataset()
    assert eval_ds_res["count"] == 11


def test_pdf_pua_normalization():
    garbled = "".join(chr(ord(c) + 0xF000) for c in "Report 46.00 mg/dL")
    assert normalize_pdf_pua(garbled) == "Report 46.00 mg/dL"


def test_conversation_history_prompt_and_query():
    rag = HealthcareRAG(api_key="", use_gemini_embeddings=False)
    history = [
        {"role": "user", "content": "What blood pressure defines Stage 2 hypertension?"},
        {"role": "assistant", "content": "Stage 2 hypertension is 140/90 mmHg or higher."},
    ]
    expanded = rag._build_retrieval_query("What about follow-up?", history)
    assert "Stage 2 hypertension" in expanded
    chunks = rag.retrieve(expanded, top_k=2)
    prompt = rag._build_prompt("What about follow-up?", chunks, history=history)
    assert "Previous Conversation:" in prompt
    assert "Stage 2 hypertension is 140/90" in prompt


def test_live_enquiry_eval_recording(tmp_path):
    log_path = tmp_path / "live_evals.json"
    sample_out = {
        "question": "How is conscious hypoglycemia treated?",
        "answer": "Use the Rule of 15 with 15 grams carbs [Source: type2_diabetes_management.md | Rule of 15].",
        "abstained": False,
        "strict_kb": False,
        "citations": [{"doc_id": "type2_diabetes_management.md", "section": "Rule of 15"}],
        "retrieved_chunks": [
            {
                "doc_id": "type2_diabetes_management.md",
                "score": 0.91,
                "rerank_score": 0.88,
                "text": "Hypoglycemia is treated with the Rule of 15 using 15 grams of fast-acting carbs.",
            }
        ],
        "retrieval_mode": "hybrid_tfidf_bm25",
        "model": "gemini-3.5-flash-lite",
        "latency_ms": 420.5,
    }
    entry = record_live_eval(sample_out, path=log_path)
    assert entry["status"] == "Grounded"
    assert entry["has_citation"] is True
    assert entry["query_coverage"] > 0.0

    loaded = load_live_evals(path=log_path)
    assert loaded["summary"]["total_enquiries"] == 1
    assert loaded["enquiries"][0]["top_source"] == "type2_diabetes_management.md"

    clear_live_evals(path=log_path)
    assert load_live_evals(path=log_path)["summary"]["total_enquiries"] == 0
