# CareLens — Healthcare RAG & Evals

A simple, transparent **Healthcare Retrieval-Augmented Generation (RAG)** application with a ChatGPT-style interface and automated **Live + Benchmark Evaluation Suite**, built with:
- **Backend**: Python + FastAPI + Google Gemini (`gemini-3.5-flash-lite`) + Hybrid Retrieval (`PureBM25` + `gemini-embedding-001` with automatic `PureTfidf` fallback) + Stage-2 Reranking
- **Frontend**: Vanilla HTML, CSS, and JavaScript (ChatGPT-style sidebar, chat history, evidence drawers, Knowledge Base inspector, and Evals dashboard)
- **Evals**:
  - **Live Enquiry Evals** (auto-updated after every chat question): Top Score, Query Coverage, Answer Grounding, Citation Rate, Latency
  - **11-Case Benchmark Suite**: `Hit@K`, `MRR`, `Context/Answer Fact Recall`, `Citation Rate`, `Abstention Accuracy`, and `Gemini LLM-as-Judge` (`Faithfulness` & `Relevance`, 1–5)

## Architecture Flowchart

```mermaid
flowchart TD
    subgraph Ingestion["1. Document Ingestion & Indexing"]
        A["Healthcare Docs (.pdf, .md, .txt)\nBuilt-in KB + POST /api/documents/upload"] --> B["Text Extraction & Cleaning\nPyMuPDF / pypdf + PUA Decoding + clean_text"]
        B --> C["Recursive Character Chunking\nrecursive_split_text (650 chars, 100 overlap)"]
        C --> D["Metadata Attachment\ndoc_id, title, section, page_number, chunk_id"]
        D --> E["Dual Indexing\nPureBM25 + PureTfidf + Cached gemini-embedding-001"]
    end

    subgraph Query["2. Conversational RAG Pipeline (POST /api/ask)"]
        F["User Question + Chat History\nLast 10 Turns from ChatGPT-Style UI"] --> G["Follow-up Query Expansion\n_build_retrieval_query"]
        G --> H["Stage-1 Hybrid Retrieval\nBM25 + Semantic Cosine Candidate Pool"]
        E --> H
        H --> I["Stage-2 Reranking\n_rerank_score (Hybrid + Term & Bigram Overlap)"]
        I --> J["Prompt Construction\nPrevious Conversation + Top-K Context + Mode"]
        J --> K["Google Gemini LLM\ngemini-3.5-flash-lite (Docs + Medical AI / Strict KB)"]
        K --> L["Grounding, Citation & Safety Check\nextract_citations + detect_abstention"]
        L --> M["Display Answer in Chat UI\nInline Source Pills + Evidence Drawer"]
    end

    subgraph Evals["3. Evaluation Suite"]
        L --> N["Live Enquiry Eval (Auto)\nevaluate_live_enquiry -> live_evals.json"]
        N --> O["Live KPIs & Table in RAG Evals Tab"]
        P["11-Case Benchmark (eval_dataset.json)\nFast or Full Mode + LLM-as-Judge"] --> Q["Benchmark KPIs & Per-Case Report\nlatest_report.json"]
    end
```

## Project Structure

```text
healthcare-rag/
├── backend/
│   ├── __init__.py
│   ├── config.py          # Loads .env settings & Vercel /tmp paths
│   ├── rag.py             # Cleaning, recursive chunking, BM25/Gemini retrieval, reranking, LLM
│   ├── evals.py           # Live per-query evals + CLI & API benchmark suite (fast & full)
│   └── main.py            # FastAPI server + static frontend hosting
├── data/
│   └── healthcare_kb/     # Curated clinical guideline markdown documents
├── evals/
│   └── eval_dataset.json  # 11 healthcare & safety abstention test cases
├── frontend/
│   ├── index.html         # ChatGPT-style UI (Clinical Chat, Knowledge Base, RAG Evals)
│   ├── styles.css
│   └── app.js
├── tests/
│   └── test_rag.py        # Pytest unit & API tests
├── pyproject.toml         # Vercel FastAPI entrypoint & dependencies
├── requirements.txt
└── .env.example
```

## Quick Start

1. **Configure API key** (stored locally in `.env`, which is git-ignored):
   ```bash
   cp .env.example .env
   # Set GEMINI_API_KEY in .env
   ```

2. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app** (serves both API and HTML/CSS/JS frontend on `http://127.0.0.1:8000`):
   ```bash
   python -m backend.main
   ```

4. **Run the evaluation suite from CLI**:
   ```bash
   # Full end-to-end Gemini RAG + LLM-as-Judge evaluation
   python -m backend.evals --mode full

   # Fast retrieval-only benchmark (offline)
   python -m backend.evals --mode fast
   ```

5. **Run unit tests**:
   ```bash
   pytest -v
   ```
