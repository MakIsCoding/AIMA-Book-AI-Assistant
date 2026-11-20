# Book Study Desk

A retrieval-augmented study tool for textbooks. Ask questions, compare topics, generate quizzes, browse
formulas and the glossary. **Every answer comes only from the book**, and every claim links to the exact
book, part, chapter, section, printed page and PDF page it came from.

The first book is *Artificial Intelligence: A Modern Approach* (Russell & Norvig, 3rd ed.).

## How it works

```
PDF ─► layout analysis ─► sections · blocks · equations · figures · key terms ─► chunks ─► BM25 + bge-m3
      (fonts, columns,     (Contents cross-check,            (formula OCR +       (section-aware,      │
       page labels)         margin terms, captions)           text-layer check)    labelled)           ▼
                                                                         query ─► RRF ─► bge-reranker ─► Gemini
```

**Ingestion** (`bookrag/ingest`) reads the PDF's typography instead of guessing:
- Body font, text column and margins are learned per book. Chapter openers, numbered headings (`17.2.1`),
  and unnumbered headings (SUMMARY, EXERCISES) are detected from size and weight.
- The printed Contents (or the PDF outline) gives canonical titles and the Part grouping, and every
  Contents entry must be found in the body; misses are listed in `report.md`.
- Running headers give **printed page numbers** (citations use the book's pages, not PDF indices).
- Superscripts and subscripts are rebuilt from font size and baseline: `O(b^{d+1})`, not `O(bd+1)`.
- Margin notes become **key terms** attached to the paragraph they sit beside (the glossary).
- Captions (`Figure 3.11 …`) and the boxed content above them become figures; pseudocode keeps its indentation.
- Display equations (math fonts plus `(17.5)` tags) are cropped and converted to LaTeX with CodeFormulaV2.
  The LaTeX is **verified against the PDF text layer**: every variable, digit and operator must match, so
  `U(s) = R(s) + γ max_{a∈A(s)} Σ_{s′} P(s′|s,a) U(s′)` keeps the book's exact symbols. Unverified equations
  are shown next to the original image.

**Chunks** never cross a section boundary. Equations stay with the sentence that introduces them, each
exercise is its own chunk, and each chapter and section gets an overview card. Every chunk carries a header
like
`AIMA (3rd ed.) | Part IV … | Chapter 17 Making Complex Decisions | 17.2 Value Iteration > 17.2.1 The Bellman equation | p. 652 | part 1 of 2`
that is indexed in **both BM25 and the vector index**, so passages are findable by location as well as content.

**Retrieval** (`bookrag/retrieval`):
- BM25 uses a notation-aware tokenizer: `A*` → `astar`, `γ` → `gamma`, and `Equation 17.5`, `Figure 3.11` and
  `Section 17.2` become exact tokens.
- It is combined with bge-m3 vectors via reciprocal rank fusion, then reranked with bge-reranker-v2-m3.
- Filters by chapter, section or content type are exact. Explicit references are pinned to the top.
- Compare and cross-reference questions are split into per-topic searches and merged.

**Answers** (`bookrag/service.py`):
- The model sees labelled sources `[S1..]` and equation/figure placeholders `{{E1}}`/`{{F1}}`. The server
  inserts the stored equation, so **formulas are never retyped by the model**.
- Citations that don't match a supplied source are removed.
- If relevance is too low, the app answers "not covered by the book" without calling the model.

## Quick start: one click

Put the book PDF in the project folder (the path is set in `books/aima3.toml`), then **double-click
`start.bat`** (or run `python -m bookrag`). It:
1. creates the Python environment on first run, using CUDA PyTorch if an NVIDIA GPU is present;
2. creates `.env` (add `GEMINI_API_KEY` for AI answers; search and browsing work without it);
3. builds any book whose data is missing or whose PDF changed;
4. builds the UI if needed;
5. starts the server and opens your browser.

Flags: `--rebuild` (force re-ingest), `--no-browser`, `--port 8080`. On a server: `docker compose up -d --build`.

## Step by step (what start.bat does)

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements-ingest.txt
# GPU (optional, much faster OCR/embedding):
pip install torch --index-url https://download.pytorch.org/whl/cu130

python -m bookrag.ingest books/aima3.toml --index   # ~10–30 min with formula OCR on a 4 GB GPU
python -m bookrag.evaluate eval/aima3_retrieval.json # retrieval quality per mode
python tests/evaluate_aima_rag.py                    # reasoning question bank: retrieval checks (no AI calls)
python tests/evaluate_aima_rag.py --answers          # ...plus generated answers, format and abstention checks
copy .env.example .env                               # add GEMINI_API_KEY
python -m bookrag.api                                # http://localhost:8000

cd frontend; npm install; npm run dev                # http://localhost:5173 (dev, proxies /api)
npm run build                                        # then the API serves the UI itself
```

Review `data/books/<id>/report.md` after ingestion: it lists chapters, page ranges and any Contents entries
that were not found.

## Adding another book

Copy `books/aima3.toml`, set `book_id`, `title`, `edition`, `authors` and `pdf`, then run the same two
commands. The parser works on **born-digital** PDFs (LaTeX, InDesign or Word output with a text layer), which
covers most academic books from the last ~25 years. Scanned books need OCR first and will give weaker
structure. Books with an embedded outline use it automatically. All built books appear in the book switcher.

## Free-tier operation

- **LLM:** `GEMINI_MODELS` is an ordered fallback chain of free models. A model that returns 429 cools down
  and the next one is used. Answers are cached in SQLite. Per-IP limits protect the shared quota, and visitors
  may add their own free key in Settings (kept in their browser only). When the quota is out, the app still
  returns the relevant passages.
- **Hosting:** see [DEPLOY.md](DEPLOY.md).

## Layout

```
bookrag/ingest     PDF → structured book (pdf.py, parse.py, formula_ocr.py, chunker.py)
bookrag/index      tokenizer + BM25/dense index build
bookrag/retrieval  store (loads books) + hybrid retriever
bookrag/llm        Gemini provider + prompts
bookrag/service.py answer/quiz orchestration      bookrag/api.py  FastAPI
frontend/          React + Vite UI                 tests/          unit tests
books/*.toml       per-book profiles               eval/           retrieval gold sets
legacy/            the previous pipeline, kept for reference
```
