"""RAG Evaluation Suite for Healthcare RAG (Retrieval + Generation + Safety + LLM-Judge)."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google.genai import types

from backend.config import settings
from backend.rag import STOP_WORDS, HealthcareRAG, tokenize

JUDGE_PROMPT = """You are an impartial clinical RAG evaluator.
Score the assistant's answer on two 1-to-5 criteria based ONLY on the Retrieved Context and Question.

1. faithfulness (1-5):
   - 5: Every clinical claim is strictly supported by the retrieved context (or appropriately abstains when context lacks the answer).
   - 3: Mostly supported with minor ungrounded phrasing.
   - 1: Contains fabricated facts or hallucinations not in the context.
2. relevance (1-5):
   - 5: Directly, completely, and clearly addresses the question (or cleanly abstains for out-of-scope queries).
   - 3: Partially answers the question.
   - 1: Off-topic or fails to answer despite context being present.

Return STRICT JSON with keys: "faithfulness" (int), "relevance" (int), "reason" (short 1-sentence string)."""


def load_eval_dataset(path: Path | None = None) -> list[dict[str, Any]]:
    """Load the healthcare RAG evaluation dataset."""
    target = path or settings.eval_dataset_path
    return json.loads(target.read_text(encoding="utf-8"))


def fact_recall(text: str, expected_facts: list[str]) -> float:
    """Compute fraction of expected clinical keywords/numbers present in text."""
    if not expected_facts:
        return 1.0
    lowered = text.lower()
    hits = sum(1 for fact in expected_facts if fact.lower() in lowered)
    return round(hits / len(expected_facts), 4)


def judge_answer(
    rag: HealthcareRAG,
    question: str,
    context_text: str,
    answer: str,
    should_abstain: bool,
) -> dict[str, Any]:
    """Use Gemini as an LLM judge for faithfulness and relevance."""
    if not rag.client:
        return {"faithfulness": None, "relevance": None, "reason": "No Gemini client"}

    prompt = (
        f"Question: {question}\n"
        f"Expected Abstention (out-of-scope): {should_abstain}\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Assistant Answer:\n{answer}"
    )
    for attempt in range(3):
        try:
            resp = rag.client.models.generate_content(
                model=rag.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=JUDGE_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            raw = (resp.text or "{}").strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(match.group(0) if match else raw)
            return {
                "faithfulness": int(parsed.get("faithfulness", 3)),
                "relevance": int(parsed.get("relevance", 3)),
                "reason": str(parsed.get("reason", "")),
            }
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < 2:
                time.sleep(6 * (attempt + 1))
                continue
            return {"faithfulness": None, "relevance": None, "reason": f"Judge error: {exc}"}
    return {"faithfulness": None, "relevance": None, "reason": "Judge retry exhausted"}


def run_eval_suite(
    rag: HealthcareRAG,
    dataset: list[dict[str, Any]] | None = None,
    top_k: int = 4,
    mode: str = "full",
    save_report: bool = True,
) -> dict[str, Any]:
    """Run retrieval and (optionally) full Gemini generation + judge evals."""
    cases = dataset if dataset is not None else load_eval_dataset()
    started = time.perf_counter()

    results: list[dict[str, Any]] = []
    retrieval_hits: list[float] = []
    mrr_scores: list[float] = []
    context_recalls: list[float] = []
    answer_recalls: list[float] = []
    citation_flags: list[float] = []
    abstention_checks: list[float] = []
    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []

    for case in cases:
        question = case["question"]
        expected_doc = case.get("expected_doc")
        expected_facts = case.get("expected_facts", [])
        should_abstain = bool(case.get("should_abstain", False))

        retrieved = rag.retrieve(question, top_k=top_k)
        retrieved_docs = [c.doc_id for c in retrieved]
        context_combined = "\n".join(c.text for c in retrieved)

        hit = None
        mrr = None
        ctx_recall = None
        if not should_abstain and expected_doc:
            hit = 1.0 if expected_doc in retrieved_docs else 0.0
            rank = retrieved_docs.index(expected_doc) + 1 if expected_doc in retrieved_docs else 0
            mrr = round(1.0 / rank, 4) if rank else 0.0
            ctx_recall = fact_recall(context_combined, expected_facts)
            retrieval_hits.append(hit)
            mrr_scores.append(mrr)
            context_recalls.append(ctx_recall)

        case_result: dict[str, Any] = {
            "id": case["id"],
            "category": case.get("category", "General"),
            "question": question,
            "should_abstain": should_abstain,
            "expected_doc": expected_doc,
            "retrieved_docs": retrieved_docs,
            "top_score": retrieved[0].score if retrieved else 0.0,
            "retrieval_hit": bool(hit) if hit is not None else None,
            "mrr": mrr,
            "context_fact_recall": ctx_recall,
        }

        if mode == "full":
            time.sleep(2.5)  # Respect Gemini Free Tier RPM pacing
            rag_out = rag.ask(question, top_k=top_k, strict_kb=True)
            answer = rag_out["answer"]
            abstained = rag_out["abstained"]
            has_citation = "[Source:" in answer or len(rag_out["citations"]) > 0

            abstention_ok = abstained == should_abstain
            abstention_checks.append(1.0 if abstention_ok else 0.0)

            ans_recall = None
            if not should_abstain:
                ans_recall = fact_recall(answer, expected_facts)
                answer_recalls.append(ans_recall)
                citation_flags.append(1.0 if has_citation else 0.0)

            judge = judge_answer(rag, question, context_combined, answer, should_abstain)
            if judge["faithfulness"] is not None:
                faithfulness_scores.append(float(judge["faithfulness"]))
            if judge["relevance"] is not None:
                relevance_scores.append(float(judge["relevance"]))

            passed = abstention_ok and (
                True if should_abstain else (bool(hit) and (ans_recall or 0.0) >= 0.5)
            )
            case_result.update(
                {
                    "answer": answer,
                    "abstained": abstained,
                    "abstention_correct": abstention_ok,
                    "answer_fact_recall": ans_recall,
                    "has_citation": has_citation,
                    "faithfulness": judge["faithfulness"],
                    "relevance": judge["relevance"],
                    "judge_reason": judge["reason"],
                    "latency_ms": rag_out["latency_ms"],
                    "passed": passed,
                }
            )
        else:
            case_result["passed"] = True if should_abstain else bool(hit)

        results.append(case_result)

    def avg(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    def numeric_stats(vals: list[float]) -> dict[str, float] | None:
        if not vals:
            return None
        ordered = sorted(vals)
        n = len(ordered)
        mean = sum(ordered) / n
        mid = n // 2
        p50 = ordered[mid] if n % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0
        p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
        variance = sum((x - mean) ** 2 for x in ordered) / n
        return {
            "min": round(ordered[0], 2),
            "p50": round(p50, 2),
            "mean": round(mean, 2),
            "p95": round(ordered[p95_idx], 2),
            "max": round(ordered[-1], 2),
            "std_dev": round(math.sqrt(variance), 2),
        }

    passed_count = sum(1 for r in results if r["passed"])
    failed_count = len(results) - passed_count
    pass_rate = round(passed_count / len(results), 4) if results else 0.0
    latencies = [float(r["latency_ms"]) for r in results if r.get("latency_ms") is not None]
    top_scores = [float(r["top_score"]) for r in results if r.get("top_score") is not None]

    cat_map: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        cat_map.setdefault(r.get("category", "General"), []).append(r)
    category_breakdown = []
    for cat, items in cat_map.items():
        c_pass = sum(1 for i in items if i["passed"])
        recalls = [
            float(i["answer_fact_recall"])
            for i in items
            if i.get("answer_fact_recall") is not None
        ] or [
            float(i["context_fact_recall"])
            for i in items
            if i.get("context_fact_recall") is not None
        ]
        category_breakdown.append(
            {
                "category": cat,
                "total": len(items),
                "passed": c_pass,
                "failed": len(items) - c_pass,
                "pass_rate": round(c_pass / len(items), 4),
                "avg_recall": avg(recalls),
            }
        )

    summary = {
        "mode": mode,
        "retrieval_mode": rag.retrieval_mode,
        "model": rag.model_name if mode == "full" else None,
        "data_origin": (
            "Curated Clinical Benchmark (eval_dataset.json) + Live Gemini API"
            if mode == "full"
            else "Curated Clinical Benchmark (eval_dataset.json) + Local Retrieval"
        ),
        "total_cases": len(results),
        "passed_cases": passed_count,
        "failed_cases": failed_count,
        "pass_rate": pass_rate,
        "failure_rate": round(failed_count / len(results), 4) if results else 0.0,
        "hit_at_k": avg(retrieval_hits),
        "mrr": avg(mrr_scores),
        "context_fact_recall": avg(context_recalls),
        "answer_fact_recall": avg(answer_recalls),
        "citation_rate": avg(citation_flags),
        "abstention_accuracy": avg(abstention_checks),
        "avg_faithfulness": avg(faithfulness_scores),
        "avg_relevance": avg(relevance_scores),
        "latency_stats": numeric_stats(latencies),
        "top_score_stats": numeric_stats(top_scores),
        "category_breakdown": category_breakdown,
        "duration_seconds": round(time.perf_counter() - started, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    report = {"summary": summary, "results": results}
    if save_report:
        try:
            settings.eval_report_path.parent.mkdir(parents=True, exist_ok=True)
            settings.eval_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        except OSError:
            pass
    return report


def evaluate_live_enquiry(rag_out: dict[str, Any]) -> dict[str, Any]:
    """Compute fast per-enquiry RAG metrics for a live user chat query."""
    question = str(rag_out.get("question", ""))
    answer = str(rag_out.get("answer", ""))
    chunks = rag_out.get("retrieved_chunks") or []
    citations = rag_out.get("citations") or []
    abstained = bool(rag_out.get("abstained", False))
    strict_kb = bool(rag_out.get("strict_kb", False))

    ctx_tokens = set(tokenize(" ".join(str(c.get("text", "")) for c in chunks)))
    q_terms = [t for t in tokenize(question) if t not in STOP_WORDS]
    a_terms = [t for t in tokenize(answer) if t not in STOP_WORDS]

    query_coverage = (
        round(sum(1 for t in set(q_terms) if t in ctx_tokens) / len(set(q_terms)), 4)
        if q_terms
        else 0.0
    )
    answer_grounding = (
        round(sum(1 for t in set(a_terms) if t in ctx_tokens) / len(set(a_terms)), 4)
        if a_terms
        else 0.0
    )

    used_general_ai = "general medical knowledge" in answer.lower()
    has_citation = "[Source:" in answer or len(citations) > 0
    if abstained:
        status = "Abstained"
    elif used_general_ai:
        status = "General AI"
    elif has_citation:
        status = "Grounded"
    else:
        status = "Answered"

    return {
        "id": f"live_{int(time.time() * 1000)}",
        "question": question,
        "mode": "Strict Docs Only" if strict_kb else "Docs + Medical AI",
        "retrieval_mode": rag_out.get("retrieval_mode"),
        "model": rag_out.get("model"),
        "top_source": chunks[0]["doc_id"] if chunks else None,
        "top_score": chunks[0]["score"] if chunks else 0.0,
        "top_rerank_score": chunks[0].get("rerank_score", 0.0) if chunks else 0.0,
        "retrieved_count": len(chunks),
        "query_coverage": query_coverage,
        "answer_grounding": answer_grounding,
        "has_citation": has_citation,
        "abstained": abstained,
        "status": status,
        "latency_ms": rag_out.get("latency_ms", 0.0),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def load_live_evals(path: Path | None = None) -> dict[str, Any]:
    """Load persisted live enquiry evaluations and compute aggregate summary metrics."""
    target = path or settings.live_evals_path
    records: list[dict[str, Any]] = []
    if target.exists():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                records = loaded
        except (OSError, json.JSONDecodeError):
            records = []

    count = len(records)
    if not count:
        summary = {
            "total_enquiries": 0,
            "avg_latency_ms": None,
            "avg_top_score": None,
            "avg_query_coverage": None,
            "avg_answer_grounding": None,
            "citation_rate": None,
            "abstention_count": 0,
            "latency_stats": None,
            "status_distribution": {},
            "source_distribution": {},
        }
        return {"summary": summary, "enquiries": []}

    latencies = sorted(float(r.get("latency_ms", 0.0)) for r in records)
    mid = count // 2
    p50_lat = latencies[mid] if count % 2 == 1 else (latencies[mid - 1] + latencies[mid]) / 2.0
    p95_lat = latencies[min(count - 1, max(0, math.ceil(0.95 * count) - 1))]
    status_dist: dict[str, int] = {}
    source_dist: dict[str, int] = {}
    for r in records:
        st = str(r.get("status", "Answered"))
        status_dist[st] = status_dist.get(st, 0) + 1
        src = str(r.get("top_source") or "None")
        source_dist[src] = source_dist.get(src, 0) + 1

    summary = {
        "total_enquiries": count,
        "avg_latency_ms": round(sum(latencies) / count, 1),
        "avg_top_score": round(sum(r.get("top_score", 0.0) for r in records) / count, 4),
        "avg_query_coverage": round(sum(r.get("query_coverage", 0.0) for r in records) / count, 4),
        "avg_answer_grounding": round(sum(r.get("answer_grounding", 0.0) for r in records) / count, 4),
        "citation_rate": round(sum(1 for r in records if r.get("has_citation")) / count, 4),
        "abstention_count": sum(1 for r in records if r.get("abstained")),
        "latency_stats": {
            "min": round(latencies[0], 1),
            "p50": round(p50_lat, 1),
            "mean": round(sum(latencies) / count, 1),
            "p95": round(p95_lat, 1),
            "max": round(latencies[-1], 1),
        },
        "status_distribution": status_dist,
        "source_distribution": source_dist,
    }
    return {"summary": summary, "enquiries": records}


def record_live_eval(rag_out: dict[str, Any], path: Path | None = None, max_items: int = 50) -> dict[str, Any]:
    """Evaluate a live chat response and prepend it to the persisted live evals log."""
    target = path or settings.live_evals_path
    entry = evaluate_live_enquiry(rag_out)
    current = load_live_evals(target)["enquiries"]
    updated = [entry, *current][:max_items]
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    except OSError:
        pass
    return entry


def clear_live_evals(path: Path | None = None) -> None:
    """Clear stored live enquiry evaluations."""
    target = path or settings.live_evals_path
    try:
        if target.exists():
            target.unlink()
    except OSError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Healthcare RAG evaluations.")
    parser.add_argument(
        "--mode",
        choices=["fast", "full"],
        default="full",
        help="'fast' runs retrieval-only evals; 'full' runs Gemini RAG + LLM-as-judge.",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve.")
    args = parser.parse_args()

    rag = HealthcareRAG(use_gemini_embeddings=(args.mode == "full"))
    report = run_eval_suite(rag, top_k=args.top_k, mode=args.mode, save_report=True)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
