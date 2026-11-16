# AIMA Production RAG: Artificial Intelligence — A Modern Approach

A deterministic, production-grade textbook retrieval and study system for *Artificial Intelligence: A Modern Approach* (Russell & Norvig, 3rd Edition).

Designed specifically for students, researchers, and engineers who need **rigorous mathematical formulas, equations, pseudocode algorithms, and exact page provenance** without hallucination or parameter drift.

---

## 🏛 Architecture & Retrieval Stack

```
                                [ Student Question ]
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
         [ BM25s Lexical ]                              [ Dense BGE-M3 ]
     Custom AIMA Symbol Normalizer                  Full In-Memory NumPy Matrix
  (Preserves A*, Q-learning, α-β, etc.)               (1024-dim Normalized)
                 │                                               │
           Top 50 Pool                                     Top 50 Pool
                 └───────────────────────┬───────────────────────┘
                                         ▼
                        [ Reciprocal Rank Fusion (RRF) ]
                                     k = 60
                                         │
                                Top 50 Unified Pool
                                         ▼
                       [ BAAI/bge-reranker-v2-m3 ]
                             Cross-Encoder Scorer
                                         │
                                   Top 6 Chunks
                                         ▼
                     [ Parent Subsection Expansion ]
                Expands child snippets to full parent text
                   with exact PDF page numbers & images
                                         │
                                         ▼
                     [ Gemini Grounded Study Assistant ]
                      Strict JSON schema validation:
                     - Verbatim quotes and equations
                     - Strict citation page range check
                     - Source-grounded practice questions
```

---

## 📁 Project Structure

```
├── step01_slice_chapters.py     # Deterministic PDF bookmark slicer & noise stripper
├── step02_parse_and_chunk.py    # Docling layout parsing, equation extractor & parent-child chunker
├── step03_build_index.py        # Symbol normalizer, BM25s indexer, and BGE-M3 dense embeddings
├── step04_retriever.py          # Hybrid RRF retriever + cross-encoder reranker + parent expander
├── step05_study_assistant.py    # Gemini structured tutor adapter with strict citation verification
├── step06_eval_harness.py       # Retrieval metrics (Recall@50, Hit@5, MRR@5)
├── step07_answer_eval.py        # End-to-end grounded answer evaluation against gold standards
├── web_app.py                   # FastAPI production server with CORS and static assets
├── static/
│   ├── index.html               # Clean, responsive web interface with dark mode
│   ├── styles.css               # Styling for markdown tables, KaTeX math blocks, and visual cards
│   └── app.js                   # Client logic with Marked, KaTeX, copy actions, and session history
├── tests/
│   ├── __init__.py
│   └── test_answer_regression.py # 17 unittests for validation, retries, and parent stitching
├── data/
│   ├── chapters/                # 24 sliced chapter PDFs with chapters_manifest.json
│   ├── processed/               # chunks.jsonl, parents.json, chapter_cache/
│   ├── index/                   # bm25s_store/ and dense_embeddings.npy
│   └── eval_questions.json      # Gold evaluation questions with target substrings
├── requirements.txt             # Exact production dependencies
└── run_project.ps1              # PowerShell environment runner with isolated cache dirs
```

---

## 🚀 Getting Started

### 1. Installation

```powershell
# In PowerShell:
.\run_project.ps1 -m pip install -r requirements.txt
```

### 2. Environment Setup

Create `.env` based on `.env.example`:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
HOST=127.0.0.1
PORT=8000
```

### 3. Pipeline Execution (End-to-End)

```powershell
# Step 1: Slice PDF into clean chapters
.\run_project.ps1 step01_slice_chapters.py

# Step 2: Parse chapters and create chunks + parent subsections
.\run_project.ps1 step02_parse_and_chunk.py

# Step 3: Build BM25s store and dense BGE-M3 index
.\run_project.ps1 step03_build_index.py

# Step 4: Run retrieval benchmark (Recall@50, Hit@5, MRR@5)
.\run_project.ps1 step06_eval_harness.py

# Step 5: Run offline regression test suite
.\run_project.ps1 -m unittest discover -s tests -v
```

### 4. Launch the Web Study Desk

```powershell
.\run_project.ps1 web_app.py
```
Open **`http://127.0.0.1:8000`** in your browser.

---

## 💡 Key Features for Math & AI Students

- **LaTeX & KaTeX Rendering**: Equations like $f(n) = g(n) + h(n)$, Bellman equations $U(s) = R(s) + \gamma \max_{a} \sum_{s'} P(s'|s,a) U(s')$, and matrix transformations are rendered clearly.
- **AIMA Symbol Normalizer**: Ensures search terms like `A*`, `IDA*`, `α-β pruning`, `TD(0)`, and `Q-learning` match accurately in lexical retrieval.
- **Strict Anti-Hallucination Guard**: Every equation claim is verified against verbatim source text or visual source renders before being displayed.
- **Parent-Child Retrieval**: Searches small ~400-token chunks for precision, but passes full subsection contexts (with formulas and definitions) to the assistant.
- **One-Click Session History & Copy**: Review past queries and copy markdown explanations directly into study notes.
