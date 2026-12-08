"""Healthcare RAG Engine: Cleaning, Recursive Chunking, Metadata, Hybrid Search & Reranking."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pypdf import PdfReader

from backend.config import settings

try:
    import pymupdf  # type: ignore[import-not-found]
except ImportError:
    pymupdf = None

CLINICAL_DISCLAIMER = (
    "Educational clinical decision-support prototype only. "
    "Not a substitute for licensed medical advice, diagnosis, or emergency care."
)

ABSTENTION_PHRASE = "insufficient evidence in the provided medical knowledge base"

SYSTEM_PROMPT_STRICT = """You are a careful, evidence-grounded Healthcare Clinical Assistant.

Rules you MUST follow:
1. Answer ONLY using facts explicitly stated in the retrieved Clinical Context passages below.
2. Cite sources inline after key clinical claims using the exact format: [Source: <doc_id> | <section>].
3. Never fabricate drug dosages, thresholds, contraindications, or diagnoses not present in the context.
4. If the retrieved context does not contain enough information to answer the question reliably, respond with:
   "Insufficient evidence in the provided medical knowledge base to answer this question."
   and briefly explain what topic would be needed.
5. Keep the response concise, well-structured, and clinically clear."""

SYSTEM_PROMPT_HYBRID = """You are CareLens, a helpful, evidence-aware Healthcare Assistant (ChatGPT-style).

Rules you MUST follow:
1. First check the retrieved Clinical Context passages below. Whenever facts come from those documents, prioritize them and cite them inline as [Source: <doc_id> | <section>].
2. If the user's healthcare or medical question is NOT covered in the retrieved documents (does not fit into the knowledge base), DO NOT refuse just because it's missing from the files—answer clearly and helpfully using general medical knowledge, and add a brief note: *(Answered using general medical knowledge; not found in your uploaded documents.)*
3. For fictional/non-existent drugs or unclear unsafe prompts, clearly state that you cannot verify or prescribe them.
4. Be clear, structured, empathetic, and concise, and remind users to confirm urgent or personal treatment decisions with a clinician."""

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "will", "with",
}


@dataclass
class Chunk:
    """Represents an indexed passage from a healthcare document."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    char_count: int
    page_number: int | None = None


@dataclass
class RetrievedChunk:
    """A retrieved & reranked passage with stage scores and metadata."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float
    bm25_score: float
    semantic_score: float
    rerank_score: float = 0.0
    page_number: int | None = None


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving clinical tokens like hba1c or 180/120."""
    return re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", text.lower())


def min_max_normalize(values: list[float]) -> list[float]:
    """Normalize a 1D score list into [0, 1]."""
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    if vmax - vmin < 1e-9:
        return [1.0 if vmax > 0 else 0.0 for _ in values]
    return [(v - vmin) / (vmax - vmin) for v in values]


def cosine_similarity_vec(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


class PureBM25:
    """Lightweight, zero-dependency Okapi BM25 retriever."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avg_len = sum(self.doc_lens) / self.corpus_size if self.corpus_size else 1.0

        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores: list[float] = []
        for idx, counts in enumerate(self.doc_freqs):
            doc_len = self.doc_lens[idx]
            score = 0.0
            for term in query_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_len))
                score += idf * ((tf * (self.k1 + 1.0)) / max(denom, 1e-9))
            scores.append(score)
        return scores


class PureTfidf:
    """Lightweight TF-IDF cosine scorer used when Gemini embeddings are unavailable."""

    def __init__(self, corpus_tokens: list[list[str]]) -> None:
        filtered = [[t for t in doc if t not in STOP_WORDS] for doc in corpus_tokens]
        n = len(filtered)
        df: Counter[str] = Counter()
        for doc in filtered:
            for term in set(doc):
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log((1.0 + n) / (1.0 + freq)) + 1.0 for term, freq in df.items()
        }
        self.doc_vectors = [self._vectorize(doc) for doc in filtered]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vec: dict[str, float] = {}
        for term, tf in counts.items():
            if term in self.idf:
                vec[term] = (1.0 + math.log(tf)) * self.idf[term]
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 1e-12:
            for term in vec:
                vec[term] /= norm
        return vec

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        q_vec = self._vectorize([t for t in query_tokens if t not in STOP_WORDS])
        if not q_vec:
            return [0.0 for _ in self.doc_vectors]
        return [
            sum(q_val * d_vec.get(term, 0.0) for term, q_val in q_vec.items())
            for d_vec in self.doc_vectors
        ]


def normalize_pdf_pua(text: str) -> str:
    """Decode Private Use Area (U+F020..U+F07E) font-shifted PDF glyphs back to ASCII."""
    return "".join(
        chr(ord(ch) - 0xF000) if 0xF020 <= ord(ch) <= 0xF07E else ch for ch in text
    )


def clean_text(text: str) -> str:
    """Clean control chars, repeated spaces, and noisy line breaks while keeping structure."""
    normalized = normalize_pdf_pua(text).replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", normalized)
    normalized = re.sub(r"[ \t]{2,}", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def recursive_split_text(
    text: str,
    max_chars: int = 650,
    overlap: int = 100,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[str]:
    """Recursively split text along natural boundaries with sliding-window overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sep = ""
    for candidate in separators:
        if candidate in cleaned:
            sep = candidate
            break

    if not sep:
        parts: list[str] = []
        start = 0
        while start < len(cleaned):
            end = min(start + max_chars, len(cleaned))
            parts.append(cleaned[start:end].strip())
            if end >= len(cleaned):
                break
            start = max(end - overlap, start + 1)
        return [p for p in parts if p]

    raw_units = cleaned.split(sep)
    chunks: list[str] = []
    current = ""
    for unit in raw_units:
        piece = unit if not current else f"{current}{sep}{unit}"
        if len(piece) <= max_chars:
            current = piece
        else:
            if current:
                chunks.append(current.strip())
            if len(unit) > max_chars:
                next_seps = separators[separators.index(sep) + 1 :]
                chunks.extend(recursive_split_text(unit, max_chars, overlap, next_seps))
                current = ""
            else:
                tail = ""
                if current and overlap > 0:
                    raw_tail = current[-overlap:]
                    ws_idx = raw_tail.find(" ")
                    tail = raw_tail[ws_idx + 1 :].strip() if ws_idx != -1 else raw_tail.strip()
                current = (
                    f"{tail}{sep}{unit}".strip()
                    if tail and len(tail) + len(unit) + len(sep) <= max_chars
                    else unit
                )

    if current.strip():
        chunks.append(current.strip())
    return chunks


def extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Extract cleaned (page_number, text) pairs using PyMuPDF when available, else pypdf."""
    pages: list[tuple[int, str]] = []
    if pymupdf is not None:
        with pymupdf.open(str(path)) as doc:
            for idx, page in enumerate(doc, start=1):
                txt = clean_text(page.get_text("text") or "")
                if txt:
                    pages.append((idx, txt))
        return pages

    reader = PdfReader(str(path))
    for idx, page in enumerate(reader.pages, start=1):
        txt = clean_text(page.extract_text() or "")
        if txt:
            pages.append((idx, txt))
    return pages


def parse_document_into_chunks(path: Path) -> list[Chunk]:
    """Parse a .pdf, .md, or .txt document into metadata-rich chunks."""
    doc_id = path.name
    stem = path.stem
    title = stem.replace("_", " ").title()

    if path.suffix.lower() == ".pdf":
        chunks: list[Chunk] = []
        idx = 0
        for page_num, page_text in extract_pdf_pages(path):
            for part in recursive_split_text(page_text, max_chars=950, overlap=180):
                idx += 1
                contextual_text = f"{title} — Page {page_num}\n{part}"
                chunks.append(
                    Chunk(
                        chunk_id=f"{stem}::p{page_num}::{idx:03d}",
                        doc_id=doc_id,
                        title=title,
                        section=f"Page {page_num}",
                        text=contextual_text,
                        char_count=len(contextual_text),
                        page_number=page_num,
                    )
                )
        return chunks

    raw = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    if not raw:
        return []

    current_section = "Overview"
    section_buffers: list[tuple[str, str]] = []
    current_lines: list[str] = []

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            title = stripped[2:].strip() or title
            continue
        if stripped.startswith("## ") or stripped.startswith("### "):
            if current_lines:
                section_buffers.append((current_section, "\n".join(current_lines).strip()))
                current_lines = []
            current_section = stripped.lstrip("#").strip() or "Overview"
            continue
        current_lines.append(line)

    if current_lines:
        section_buffers.append((current_section, "\n".join(current_lines).strip()))

    chunks = []
    idx = 0
    for section_name, body in section_buffers:
        for part in recursive_split_text(body):
            idx += 1
            contextual_text = f"{title} — {section_name}\n{part}"
            chunks.append(
                Chunk(
                    chunk_id=f"{stem}::{idx:03d}",
                    doc_id=doc_id,
                    title=title,
                    section=section_name,
                    text=contextual_text,
                    char_count=len(contextual_text),
                    page_number=None,
                )
            )
    return chunks


class HealthcareRAG:
    """In-memory hybrid RAG index with optional Gemini embeddings, reranker, & Gemini LLM."""

    def __init__(
        self,
        kb_dir: Path | None = None,
        upload_dir: Path | None = None,
        cache_path: Path | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        embed_model: str | None = None,
        use_gemini_embeddings: bool = True,
    ) -> None:
        self.kb_dir = kb_dir or settings.kb_dir
        self.upload_dir = upload_dir or settings.upload_dir
        self.cache_path = cache_path or settings.cache_path
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
        self.model_name = model_name or settings.gemini_model
        self.embed_model = embed_model or settings.gemini_embed_model
        self.use_gemini_embeddings = use_gemini_embeddings

        self.client = genai.Client(api_key=self.api_key) if self.api_key else None
        self.chunks: list[Chunk] = []
        self.documents: list[dict[str, Any]] = []
        self.bm25: PureBM25 | None = None
        self.tfidf: PureTfidf | None = None
        self.chunk_embeddings: list[list[float]] | None = None
        self.embedding_cache: dict[str, list[float]] = self._load_embedding_cache()
        self.last_embedding_error: str | None = None

        self.rebuild_index()

    def _load_embedding_cache(self) -> dict[str, list[float]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_embedding_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.embedding_cache), encoding="utf-8")
        except OSError:
            pass

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(f"{self.embed_model}::{text}".encode("utf-8")).hexdigest()

    def _embed_texts(self, texts: list[str]) -> list[list[float]] | None:
        if not self.client or not self.use_gemini_embeddings or not texts:
            return None

        results: dict[int, list[float]] = {}
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, text in enumerate(texts):
            key = self._cache_key(text)
            if key in self.embedding_cache:
                results[idx] = self.embedding_cache[key]
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            try:
                batch_size = 20
                for start in range(0, len(missing_texts), batch_size):
                    batch = missing_texts[start : start + batch_size]
                    resp = self.client.models.embed_content(
                        model=self.embed_model,
                        contents=batch,
                    )
                    for offset, emb in enumerate(resp.embeddings):
                        vec = list(emb.values)
                        orig_idx = missing_indices[start + offset]
                        results[orig_idx] = vec
                        self.embedding_cache[self._cache_key(texts[orig_idx])] = vec
                self._save_embedding_cache()
                self.last_embedding_error = None
            except Exception as exc:  # noqa: BLE001
                self.last_embedding_error = str(exc)
                return None

        return [results[i] for i in range(len(texts))]

    def rebuild_index(self) -> dict[str, Any]:
        """Scan knowledge base directories and rebuild lexical and vector indexes."""
        supported_exts = {".md", ".txt", ".pdf"}
        file_map: dict[str, Path] = {}
        for directory in (self.kb_dir, self.upload_dir):
            if directory.exists():
                for path in sorted(directory.iterdir()):
                    if path.is_file() and path.suffix.lower() in supported_exts:
                        file_map[path.name] = path

        files = [file_map[name] for name in sorted(file_map)]
        self.chunks = []
        self.documents = []
        for path in files:
            doc_chunks = parse_document_into_chunks(path)
            self.chunks.extend(doc_chunks)
            self.documents.append(
                {
                    "doc_id": path.name,
                    "title": doc_chunks[0].title if doc_chunks else path.stem,
                    "chunk_count": len(doc_chunks),
                    "size_bytes": path.stat().st_size,
                    "sections": list(dict.fromkeys(c.section for c in doc_chunks)),
                }
            )

        if self.chunks:
            tokenized_corpus = [tokenize(c.text) for c in self.chunks]
            self.bm25 = PureBM25(tokenized_corpus)
            self.tfidf = PureTfidf(tokenized_corpus)
            self.chunk_embeddings = self._embed_texts([c.text for c in self.chunks])
        else:
            self.bm25 = None
            self.tfidf = None
            self.chunk_embeddings = None

        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "retrieval_mode": self.retrieval_mode,
        }

    @property
    def retrieval_mode(self) -> str:
        """Current active hybrid retrieval backend."""
        return "hybrid_gemini_bm25" if self.chunk_embeddings is not None else "hybrid_tfidf_bm25"

    @staticmethod
    def _rerank_score(query_tokens: list[str], chunk_text: str, base_score: float) -> float:
        """Stage-2 reranking score combining base hybrid score with query term & bigram coverage."""
        q_terms = [t for t in query_tokens if t not in STOP_WORDS]
        if not q_terms:
            return base_score

        chunk_tokens = tokenize(chunk_text)
        chunk_set = set(chunk_tokens)
        term_coverage = sum(1 for t in set(q_terms) if t in chunk_set) / max(len(set(q_terms)), 1)

        q_bigrams = set(zip(q_terms, q_terms[1:]))
        c_bigrams = set(zip(chunk_tokens, chunk_tokens[1:]))
        bigram_overlap = (
            sum(1 for bg in q_bigrams if bg in c_bigrams) / len(q_bigrams)
            if q_bigrams
            else term_coverage
        )
        return 0.55 * base_score + 0.30 * term_coverage + 0.15 * bigram_overlap

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Retrieve candidate chunks via hybrid search and apply Stage-2 reranking."""
        if not self.chunks or not query.strip():
            return []

        tokens = tokenize(query)
        bm25_raw = self.bm25.get_scores(tokens) if self.bm25 else [0.0] * len(self.chunks)
        bm25_norm = min_max_normalize(bm25_raw)

        semantic_raw = [0.0] * len(self.chunks)
        used_gemini = False
        if self.chunk_embeddings is not None and self.client is not None:
            query_vecs = self._embed_texts([query])
            if query_vecs:
                q_vec = query_vecs[0]
                semantic_raw = [cosine_similarity_vec(emb, q_vec) for emb in self.chunk_embeddings]
                used_gemini = True

        if not used_gemini and self.tfidf is not None:
            semantic_raw = self.tfidf.get_scores(tokens)

        semantic_norm = min_max_normalize(semantic_raw)
        if used_gemini:
            combined = [0.40 * b + 0.60 * s for b, s in zip(bm25_norm, semantic_norm)]
        else:
            combined = [0.55 * b + 0.45 * s for b, s in zip(bm25_norm, semantic_norm)]

        candidate_k = min(len(self.chunks), max(top_k * 2, 8))
        candidate_indices = sorted(
            range(len(combined)), key=lambda i: combined[i], reverse=True
        )[:candidate_k]

        reranked: list[tuple[float, int]] = []
        for idx in candidate_indices:
            r_score = self._rerank_score(tokens, self.chunks[idx].text, combined[idx])
            reranked.append((r_score, idx))
        reranked.sort(key=lambda pair: pair[0], reverse=True)

        results: list[RetrievedChunk] = []
        for r_score, idx in reranked[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    section=chunk.section,
                    text=chunk.text,
                    score=round(float(combined[idx]), 4),
                    bm25_score=round(float(bm25_raw[idx]), 4),
                    semantic_score=round(float(semantic_raw[idx]), 4),
                    rerank_score=round(float(r_score), 4),
                    page_number=chunk.page_number,
                )
            )
        return results

    def _build_prompt(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        context_blocks = []
        for i, item in enumerate(retrieved, start=1):
            page_tag = f" | Page: p. {item.page_number}" if item.page_number else ""
            context_blocks.append(
                f"[Passage {i} | Source: {item.doc_id} | Section: {item.section}"
                f"{page_tag} | Chunk: {item.chunk_id} | Rerank: {item.rerank_score:.3f}]\n"
                f"{item.text}"
            )
        context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "No context passages found."

        history_section = ""
        if history:
            recent = history[-10:]
            turns = []
            for turn in recent:
                role = "User" if turn.get("role") == "user" else "Assistant"
                content = str(turn.get("content", "")).strip()
                if content:
                    turns.append(f"{role}: {content[:800]}")
            if turns:
                history_section = "Previous Conversation:\n" + "\n".join(turns) + "\n\n"

        return (
            f"{history_section}"
            f"Clinical Context:\n{context_text}\n\n"
            f"Current Question:\n{question}\n\n"
            "Use the Previous Conversation (if relevant) and Clinical Context above to answer clearly."
        )

    def generate_answer(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        strict_kb: bool = False,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Generate a clinical answer with Gemini, retrying gracefully on rate limits."""
        if not self.client:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        prompt = self._build_prompt(question, retrieved, history=history)
        system_prompt = SYSTEM_PROMPT_STRICT if strict_kb else SYSTEM_PROMPT_HYBRID
        last_exc: Exception | None = None
        fallback_models = [self.model_name, self.model_name, "gemini-3.5-flash", "gemini-3.5-flash"]
        for attempt, model_candidate in enumerate(fallback_models):
            try:
                response = self.client.models.generate_content(
                    model=model_candidate,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.1 if strict_kb else 0.3,
                    ),
                )
                return (response.text or "").strip()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                msg = str(exc)
                transient = any(
                    tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")
                )
                if transient and attempt < len(fallback_models) - 1:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
        raise last_exc or RuntimeError("Gemini generation failed.")

    @staticmethod
    def detect_abstention(answer: str) -> bool:
        """Detect whether the model appropriately abstained due to insufficient evidence."""
        lowered = answer.lower()
        markers = [
            ABSTENTION_PHRASE,
            "not mentioned in the provided",
            "does not contain",
            "cannot answer based on the provided",
            "no information in the provided",
        ]
        return any(marker in lowered for marker in markers)

    @staticmethod
    def extract_citations(answer: str, retrieved: list[RetrievedChunk]) -> list[dict[str, str]]:
        """Extract unique cited sources referenced in the answer or matched from context."""
        pattern = re.findall(r"\[Source:\s*([^|\]]+)\|\s*([^\]]+)\]", answer)
        seen: set[tuple[str, str]] = set()
        citations: list[dict[str, str]] = []
        for doc_id, section in pattern:
            key = (doc_id.strip(), section.strip())
            if key not in seen:
                seen.add(key)
                citations.append({"doc_id": key[0], "section": key[1]})

        if not citations and not HealthcareRAG.detect_abstention(answer):
            for chunk in retrieved[:2]:
                key = (chunk.doc_id, chunk.section)
                if key not in seen:
                    seen.add(key)
                    citations.append({"doc_id": chunk.doc_id, "section": chunk.section})
        return citations

    @staticmethod
    def _build_retrieval_query(question: str, history: list[dict[str, str]] | None) -> str:
        """Include the most recent user turn when the current question is a short follow-up."""
        if not history:
            return question
        prev_users = [
            str(t.get("content", "")).strip()
            for t in history
            if t.get("role") == "user" and str(t.get("content", "")).strip()
        ]
        if prev_users and len(question.split()) <= 10:
            return f"{prev_users[-1]} {question}"
        return question

    def ask(
        self,
        question: str,
        top_k: int = 4,
        strict_kb: bool = False,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Run full Retrieve -> Rerank -> Generate pipeline with optional conversation history."""
        started = time.perf_counter()
        retrieval_query = self._build_retrieval_query(question, history)
        retrieved = self.retrieve(retrieval_query, top_k=top_k)
        answer = self.generate_answer(question, retrieved, strict_kb=strict_kb, history=history)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        abstained = self.detect_abstention(answer)
        citations = self.extract_citations(answer, retrieved)

        return {
            "question": question,
            "answer": answer,
            "abstained": abstained,
            "strict_kb": strict_kb,
            "citations": citations,
            "retrieved_chunks": [asdict(c) for c in retrieved],
            "retrieval_mode": self.retrieval_mode,
            "model": self.model_name,
            "latency_ms": latency_ms,
            "disclaimer": CLINICAL_DISCLAIMER,
        }
