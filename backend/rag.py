"""Simple Healthcare RAG Engine using Pure-Python BM25 + Gemini Embeddings/TF-IDF and Gemini."""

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


@dataclass
class RetrievedChunk:
    """A retrieved passage with hybrid similarity score."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float
    bm25_score: float
    semantic_score: float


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


def split_long_text(text: str, max_chars: int = 650, overlap: int = 100) -> list[str]:
    """Split a long section into overlapping character windows on sentence/word boundaries."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    parts: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + max_chars, len(cleaned))
        if end < len(cleaned):
            split_at = cleaned.rfind(". ", start + max_chars // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at + 1
        snippet = cleaned[start:end].strip()
        if snippet:
            parts.append(snippet)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return parts


def normalize_pdf_pua(text: str) -> str:
    """Decode Private Use Area (U+F020..U+F07E) font-shifted PDF glyphs back to ASCII."""
    return "".join(
        chr(ord(ch) - 0xF000) if 0xF020 <= ord(ch) <= 0xF07E else ch for ch in text
    )


def read_document_text(path: Path) -> str:
    """Extract text from .md, .txt, or .pdf files."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [normalize_pdf_pua(page.extract_text() or "") for page in reader.pages]
        return "\n\n".join(pages).strip()
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def parse_document_into_chunks(path: Path) -> list[Chunk]:
    """Parse a healthcare document into section-aware chunks."""
    raw = read_document_text(path)
    if not raw:
        return []

    doc_id = path.name
    stem = path.stem
    lines = raw.splitlines()
    title = stem.replace("_", " ").title()
    current_section = "Overview"
    section_buffers: list[tuple[str, str]] = []
    current_lines: list[str] = []

    for line in lines:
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

    chunks: list[Chunk] = []
    idx = 0
    for section_name, body in section_buffers:
        for part in split_long_text(body):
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
                )
            )
    return chunks


class HealthcareRAG:
    """In-memory hybrid RAG index with optional Gemini embeddings & Gemini generation."""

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

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Retrieve the top-k most relevant chunks using hybrid scoring."""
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

        ranked_indices = sorted(range(len(combined)), key=lambda i: combined[i], reverse=True)[:top_k]
        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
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
                )
            )
        return results

    def _build_prompt(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        context_blocks = []
        for i, item in enumerate(retrieved, start=1):
            context_blocks.append(
                f"[Passage {i} | Source: {item.doc_id} | Section: {item.section} | Score: {item.score:.3f}]\n"
                f"{item.text}"
            )
        context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "No context passages found."
        return (
            f"Clinical Context:\n{context_text}\n\n"
            f"User Question:\n{question}\n\n"
            "Provide an evidence-based response strictly grounded in the Clinical Context above."
        )

    def generate_answer(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        strict_kb: bool = False,
    ) -> str:
        """Generate a clinical answer with Gemini, retrying gracefully on rate limits."""
        if not self.client:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        prompt = self._build_prompt(question, retrieved)
        system_prompt = SYSTEM_PROMPT_STRICT if strict_kb else SYSTEM_PROMPT_HYBRID
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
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
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < 3:
                    time.sleep(5 * (attempt + 1))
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

    def ask(self, question: str, top_k: int = 4, strict_kb: bool = False) -> dict[str, Any]:
        """Run full Retrieve + Generate pipeline for a healthcare query."""
        started = time.perf_counter()
        retrieved = self.retrieve(question, top_k=top_k)
        answer = self.generate_answer(question, retrieved, strict_kb=strict_kb)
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
