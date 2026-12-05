# CareLens — Healthcare RAG & Evals

A simple, transparent **Healthcare Retrieval-Augmented Generation (RAG)** application with an automated **Evaluation Suite**, built with:
- **Backend**: Python + FastAPI + Google Gemini (`google-genai`) + Hybrid Retrieval (`BM25` + `gemini-embedding-001` with automatic `TF-IDF` fallback)
- **Frontend**: Vanilla HTML, CSS, and JavaScript (zero build step)
- **Evals**: Retrieval metrics (`Hit@K`, `MRR`, `Context Fact Recall`), Answer metrics (`Answer Fact Recall`, `Citation Rate`), Clinical Safety (`Abstention Accuracy`), and `Gemini LLM-as-Judge` (`Faithfulness` & `Relevance`, 1–5)

## Project Structure

```text
healthcare-rag/
├── backend/
│   ├── config.py          # Loads .env settings
│   ├── rag.py             # Section-aware chunking, hybrid retrieval, Gemini generation
│   ├── evals.py           # CLI & API evaluation runner (fast & full modes)
│   └── main.py            # FastAPI server + static frontend hosting
├── data/
│   └── healthcare_kb/     # Curated clinical guideline markdown documents
├── evals/
│   └── eval_dataset.json  # 11 healthcare & safety abstention test cases
├── frontend/
│   ├── index.html         # 3-tab clinical UI (Q&A, Knowledge Base, RAG Evals)
│   ├── styles.css
│   └── app.js
├── tests/
│   └── test_rag.py        # Pytest unit & API tests
├── .env.example
└── requirements.txt
```

## Quick Start

1. **Configure API key** (already configured locally in `.env`, which is git-ignored):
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
