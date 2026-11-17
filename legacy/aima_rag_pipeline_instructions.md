# MASTER PROMPT FOR CODING AGENT: AIMA (Russell & Norvig) Production RAG Pipeline

## Role & Architecture Mandate
You are refactoring our existing first-pass RAG pipeline for *Artificial Intelligence: A Modern Approach* (Russell & Norvig, AIMA) into a deterministic, production-grade textbook retrieval and study system.

### CRITICAL ARCHITECTURAL RULES — READ BEFORE WRITING CODE:
1. **DO NOT build LLM-based "Multi-Agent Structure/Layout/Noise/Metadata Parsers."** Running LLM agents across 1,100+ pages of PDF text causes schema drift, high latency, and token waste. Instead, use deterministic layout-aware parsing (`PyMuPDF` + `docling`).
2. **Process Chapter-by-Chapter with Checkpointing:** Because AIMA is over 1,100 pages, split and parse the book **chapter-by-chapter** using the PDF's built-in Table of Contents (`fitz.get_toc()`). Save each chapter's parsed chunks to disk so we can inspect chapters individually (especially math-heavy chapters like Probability and Reinforcement Learning) and resume without re-parsing the whole book.
3. **Strip & Tag Noise Deterministically:**
   - **Hard-exclude** Front Matter (Preface, About the Authors, TOC) and Back Matter (Bibliography, Index) before parsing.
   - **Soft-tag** end-of-chapter *"Bibliographical and Historical Notes"*, *"Exercises"*, and *"Summary"* with `section_type="notes_or_exercises"`. Filter them out by default during concept queries (`section_type="core_text"`), unless the user explicitly asks for exercises or historical notes.
4. **Breadcrumb Contextualization:** Every chunk MUST have its full hierarchical path prepended (`Chapter X -> Section X.Y -> Subsection X.Y.Z`) *before* BM25 tokenization, dense embedding, and cross-encoder reranking.
5. **Retrieve Small, Generate Big (Parent-Child):** Index and rerank on ~400-token child chunks, but pass the **entire parent subsection text** (with exact page numbers) to the LLM so pseudocode figures, equations, and explanations stay together.
6. **Zero-Tuning Hybrid Retrieval:**
   - **BM25 (`bm25s`)** with a custom **AIMA Symbol Normalizer** so tokens like `A*`, `IDA*`, $\alpha$-$\beta$, $\text{TD}(\lambda)$, and `Q-learning` are never stripped by default regex tokenizers.
   - **Dense Retriever (`BAAI/bge-m3`)** stored as an in-memory normalized NumPy matrix (`.npy`).
   - **Reciprocal Rank Fusion (RRF, $k=60$)** merging the Top 50 from BM25 and Top 50 from Dense (no score weight tuning).
   - **Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`)** scoring the Top 50 RRF pool down to the Top 6 chunks, which then expand to their unique parent subsections.

---

## Step 1: Environment Dependencies (`requirements.txt`)

Install these exact packages:

```bash
pip install pymupdf docling docling-core transformers sentence-transformers bm25s numpy pydantic torch tqdm
```

---

## Step 2: Deterministic Chapter Slicer & Noise Stripper (`step01_slice_chapters.py`)

Use `PyMuPDF` (`fitz`) to inspect the PDF bookmark tree (`get_toc()`), automatically discard Front Matter, Bibliography, and the back-of-book Index, and slice AIMA into individual chapter PDFs with a manifest tracking the exact page offset.

```python
# step01_slice_chapters.py
import fitz  # PyMuPDF
import json
import re
from pathlib import Path

SKIP_LEVEL1_PATTERNS = [
    r"^cover", r"^title", r"^copyright", r"^preface", r"^about the authors",
    r"^contents", r"^table of contents", r"^bibliography", r"^index", r"^references"
]

def should_skip_top_section(title: str) -> bool:
    t = title.strip().lower()
    return any(re.search(pat, t) for pat in SKIP_LEVEL1_PATTERNS)

def slice_book_into_chapters(pdf_path: str, output_dir: str = "data/chapters"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    toc = doc.get_toc()  # List of [level, title, page_1_based]

    if not toc:
        raise ValueError("PDF has no embedded TOC bookmarks. Inspect headings manually.")

    # Detect whether top-level is "Part" or "Chapter"
    has_parts = any(re.match(r"^part\s+[ivx\d]+", item[1].strip().lower()) for item in toc if item[0] == 1)
    chapter_level = 2 if has_parts else 1

    raw_entries = []
    for idx, (level, title, page_num) in enumerate(toc):
        if level <= chapter_level:
            raw_entries.append({"level": level, "title": title.strip(), "start_pdf_page": page_num})

    chapters_manifest = []
    current_part = "General"

    for i, entry in enumerate(raw_entries):
        title = entry["title"]
        if re.match(r"^part\s+[ivx\d]+", title.lower()):
            current_part = title
            continue

        if should_skip_top_section(title):
            print(f"[SKIP NOISE] {title} (starts at PDF page {entry['start_pdf_page']})")
            continue

        start_page = entry["start_pdf_page"]  # 1-based
        # End page is right before the next entry of same or higher level
        if i + 1 < len(raw_entries):
            end_page = raw_entries[i + 1]["start_pdf_page"] - 1
        else:
            end_page = len(doc)

        if end_page < start_page:
            end_page = start_page

        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", title.lower()).strip("_")[:60]
        chapter_filename = f"ch_{len(chapters_manifest)+1:02d}_{safe_name}.pdf"
        chapter_filepath = out_path / chapter_filename

        # Extract sub-PDF for this chapter
        sub_doc = fitz.open()
        sub_doc.insert_pdf(doc, from_page=start_page - 1, to_page=end_page - 1)
        sub_doc.save(str(chapter_filepath))
        sub_doc.close()

        meta = {
            "chapter_index": len(chapters_manifest) + 1,
            "part_title": current_part,
            "chapter_title": title,
            "pdf_file": str(chapter_filepath),
            "pdf_start_page": start_page,
            "pdf_end_page": end_page,
        }
        chapters_manifest.append(meta)
        print(f"[SAVED] {chapter_filename} | Pages {start_page}-{end_page} | {title}")

    manifest_path = out_path / "chapters_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(chapters_manifest, f, indent=2)

    print(f"\nSaved {len(chapters_manifest)} clean chapters to {manifest_path}")

if __name__ == "__main__":
    # Replace with actual path to Russell & Norvig PDF
    slice_book_into_chapters("aima.pdf")
```

---

## Step 3: Chapter-by-Chapter Layout Parsing & Parent-Child Chunking (`step02_parse_and_chunk.py`)

This script iterates through the sliced chapter PDFs, uses `docling` and `HybridChunker` (`max_tokens=400`) to preserve formulas, pseudocode blocks, and heading hierarchies, tags exercises/notes, and writes both **child chunks** (`chunks.jsonl`) and **parent subsections** (`parents.json`). Run it on 1 or 2 chapters first (`max_chapters=2`) to verify quality before running the full book.

```python
# step02_parse_and_chunk.py
import json
import re
from pathlib import Path
from typing import Optional
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from transformers import AutoTokenizer

NOTES_AND_EXERCISES_KEYWORDS = [
    "bibliographical and historical notes",
    "bibliographical notes",
    "historical notes",
    "exercises",
    "summary",
]

def classify_section_type(headings: list[str]) -> str:
    joined = " ".join(headings).lower()
    for kw in NOTES_AND_EXERCISES_KEYWORDS:
        if kw in joined:
            return "notes_or_exercises"
    return "core_text"

def clean_running_headers(text: str) -> str:
    # Remove stray running headers like "Chapter 3  Solving Problems by Searching   85"
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if re.match(r"^(chapter|section)\s+\d+.*\d+$", stripped.lower()) and len(stripped) < 90:
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()

def parse_chapters(
    manifest_path: str = "data/chapters/chapters_manifest.json",
    output_dir: str = "data/processed",
    model_id: str = "BAAI/bge-m3",
    max_tokens: int = 400,
    max_chapters: Optional[int] = None,  # Set to 2 to test on first 2 chapters!
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    per_chapter_dir = out_path / "chapter_cache"
    per_chapter_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "r", encoding="utf-8") as f:
        chapters = json.load(f)

    if max_chapters is not None:
        chapters = chapters[:max_chapters]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    converter = DocumentConverter()
    chunker = HybridChunker(tokenizer=tokenizer, max_tokens=max_tokens, merge_peers=True)

    all_chunks = []
    parent_subsections = {}
    global_chunk_id = 0

    for ch_meta in chapters:
        ch_idx = ch_meta["chapter_index"]
        ch_title = ch_meta["chapter_title"]
        page_offset = ch_meta["pdf_start_page"] - 1
        cache_file = per_chapter_dir / f"ch_{ch_idx:02d}_chunks.json"

        # Load from cache if already parsed
        if cache_file.exists():
            print(f"[CACHE HIT] Loading Chapter {ch_idx}: {ch_title}")
            with open(cache_file, "r", encoding="utf-8") as cf:
                ch_chunks = json.load(cf)
        else:
            print(f"[PARSING] Chapter {ch_idx}: {ch_title} ...")
            conv_res = converter.convert(ch_meta["pdf_file"])
            dl_doc = conv_res.document

            ch_chunks = []
            for raw_chunk in chunker.chunk(dl_doc=dl_doc):
                raw_text = clean_running_headers(raw_chunk.text)
                if len(raw_text.strip()) < 30:
                    continue

                raw_headings = list(raw_chunk.meta.headings) if raw_chunk.meta.headings else []
                # Ensure chapter title is always at the root of the breadcrumb
                if not raw_headings or ch_title.lower() not in raw_headings[0].lower():
                    headings = [ch_title] + raw_headings
                else:
                    headings = raw_headings

                breadcrumb = " > ".join(headings)
                sec_type = classify_section_type(headings)

                # Calculate absolute PDF page numbers
                local_pages = {
                    prov.page_no
                    for item in raw_chunk.meta.doc_items
                    for prov in getattr(item, "prov", [])
                    if hasattr(prov, "page_no")
                }
                abs_pages = sorted([p + page_offset for p in local_pages]) if local_pages else [ch_meta["pdf_start_page"]]

                # Prepend explicit breadcrumb before both BM25 and Dense embedding
                contextualized_text = f"[{breadcrumb}]\n{raw_text}"

                ch_chunks.append({
                    "chapter_index": ch_idx,
                    "part_title": ch_meta["part_title"],
                    "chapter_title": ch_title,
                    "headings": headings,
                    "breadcrumb": breadcrumb,
                    "parent_id": f"ch{ch_idx:02d}::{breadcrumb}",
                    "section_type": sec_type,
                    "pages": abs_pages,
                    "raw_text": raw_text,
                    "contextualized_text": contextualized_text,
                })

            with open(cache_file, "w", encoding="utf-8") as cf:
                json.dump(ch_chunks, cf, indent=2, ensure_ascii=False)

        # Register into global list & build Parent Subsection store
        for item in ch_chunks:
            item["chunk_id"] = global_chunk_id
            global_chunk_id += 1
            all_chunks.append(item)

            pid = item["parent_id"]
            if pid not in parent_subsections:
                parent_subsections[pid] = {
                    "parent_id": pid,
                    "chapter_index": item["chapter_index"],
                    "chapter_title": item["chapter_title"],
                    "breadcrumb": item["breadcrumb"],
                    "section_type": item["section_type"],
                    "pages": set(),
                    "texts": [],
                }
            parent_subsections[pid]["pages"].update(item["pages"])
            parent_subsections[pid]["texts"].append(item["raw_text"])

    # Save child chunks JSONL
    chunks_jsonl_path = out_path / "chunks.jsonl"
    with open(chunks_jsonl_path, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Finalize and save parent subsections JSON
    serializable_parents = {}
    for pid, pdata in parent_subsections.items():
        serializable_parents[pid] = {
            "parent_id": pid,
            "chapter_index": pdata["chapter_index"],
            "chapter_title": pdata["chapter_title"],
            "breadcrumb": pdata["breadcrumb"],
            "section_type": pdata["section_type"],
            "pages": sorted(list(pdata["pages"])),
            "full_subsection_text": "\n\n".join(pdata["texts"]),
        }

    parents_json_path = out_path / "parents.json"
    with open(parents_json_path, "w", encoding="utf-8") as f:
        json.dump(serializable_parents, f, indent=2, ensure_ascii=False)

    print(f"Done! Indexed {len(all_chunks)} child chunks across {len(serializable_parents)} parent subsections.")

if __name__ == "__main__":
    # Set max_chapters=2 first to eyeball math/search formatting, then set max_chapters=None for full book
    parse_chapters(max_chapters=None)
```

---

## Step 4: AIMA Symbol Normalizer + Hybrid Indexing (`step03_build_index.py`)

Default regex tokenizers drop single-character tokens (`A*` disappears) and split hyphenated notation (`Q-learning` becomes `learning`, $\alpha$-$\beta$ disappears). This module normalizes AI notation identically across chunks and queries, then builds the `bm25s` index and `BAAI/bge-m3` NumPy matrix.

```python
# step03_build_index.py
import json
import re
from pathlib import Path
import numpy as np
import bm25s
from sentence_transformers import SentenceTransformer

# Order matters: longer/more specific patterns first
AIMA_SYMBOL_PATTERNS = [
    (r"\bida\s*\*", " idastar "),
    (r"\bsma\s*\*", " smastar "),
    (r"\bao\s*\*", " aostar "),
    (r"\ba\s*\*", " astar "),
    (r"\u03b1\s*[-\u2013\u2014]\s*\u03b2", " alphabeta "),
    (r"\balpha\s*[-\u2013\u2014]\s*beta\b", " alphabeta "),
    (r"\btd\s*\(\s*\u03bb\s*\)", " tdlambda "),
    (r"\btd\s*\(\s*lambda\s*\)", " tdlambda "),
    (r"\btd\s*\(\s*0\s*\)", " tdzero "),
    (r"\bq\s*[-\u2013\u2014]\s*learning\b", " qlearning "),
    (r"\bq\s*[-\u2013\u2014]\s*value\b", " qvalue "),
    (r"\bq\s*\(\s*s\s*,\s*a\s*\)", " qsa_function "),
    (r"\bk\s*[-\u2013\u2014]\s*nn\b", " knearest "),
    (r"\bk\s*[-\u2013\u2014]\s*nearest\b", " knearest "),
    (r"\bk\s*[-\u2013\u2014]\s*means\b", " kmeans "),
    (r"\bn\s*[-\u2013\u2014]\s*queens\b", " nqueens "),
    (r"\b8\s*[-\u2013\u2014]\s*queens\b", " eightqueens "),
    (r"\b8\s*[-\u2013\u2014]\s*puzzle\b", " eightpuzzle "),
    (r"\b15\s*[-\u2013\u2014]\s*puzzle\b", " fifteenpuzzle "),
    (r"\bd\s*[-\u2013\u2014]\s*separation\b", " dseparation "),
    (r"\bbelief\s*[-\u2013\u2014]\s*state\b", " beliefstate "),
    (r"\barc\s*[-\u2013\u2014]\s*consistency\b", " arcconsistency "),
    (r"\bac\s*[-\u2013\u2014]\s*3\b", " ac3_algorithm "),
    (r"\bpc\s*[-\u2013\u2014]\s*2\b", " pc2_algorithm "),
    (r"\bl\s*1\b|\bl_1\b", " l1norm "),
    (r"\bl\s*2\b|\bl_2\b", " l2norm "),
    (r"\bnp\s*[-\u2013\u2014]\s*hard\b", " nphard "),
    (r"\bnp\s*[-\u2013\u2014]\s*complete\b", " npcomplete "),
    (r"\btf\s*[-\u2013\u2014]\s*idf\b", " tfidf "),
    (r"\bf\s*\(\s*n\s*\)\s*=\s*g\s*\(\s*n\s*\)\s*\+\s*h\s*\(\s*n\s*\)", " fngnhn_astar_formula "),
]

COMPILED_PATTERNS = [(re.compile(pat, re.IGNORECASE), repl) for pat, repl in AIMA_SYMBOL_PATTERNS]

def normalize_aima_text(text: str) -> str:
    norm = text.lower()
    for regex, repl in COMPILED_PATTERNS:
        norm = regex.sub(repl, norm)
    return norm

def build_hybrid_index(
    chunks_path: str = "data/processed/chunks.jsonl",
    index_dir: str = "data/index",
    embed_model_name: str = "BAAI/bge-m3",
):
    idx_path = Path(index_dir)
    idx_path.mkdir(parents=True, exist_ok=True)

    chunks = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    print(f"Loaded {len(chunks)} total chunks. Building BM25s index...")
    normalized_texts = [normalize_aima_text(c["contextualized_text"]) for c in chunks]
    corpus_tokens = bm25s.tokenize(normalized_texts, stopwords="en", stemmer=None)

    bm25_retriever = bm25s.BM25(k1=1.2, b=0.75)
    bm25_retriever.index(corpus_tokens)
    bm25_retriever.save(str(idx_path / "bm25s_store"))

    print(f"Encoding dense embeddings with {embed_model_name}...")
    embedder = SentenceTransformer(embed_model_name)
    dense_matrix = embedder.encode(
        [c["contextualized_text"] for c in chunks],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    np.save(idx_path / "dense_embeddings.npy", dense_matrix)
    print(f"Saved BM25s store and dense matrix {dense_matrix.shape} to {idx_path}")

if __name__ == "__main__":
    build_hybrid_index()
```

---

## Step 5: Hybrid Retriever with RRF ($k=60$), Reranker & Parent Expansion (`step04_retriever.py`)

This class loads the index in milliseconds, filters out `notes_or_exercises` by default, retrieves the Top 50 from BM25s and Top 50 from Dense, fuses them via Reciprocal Rank Fusion, reranks the Top 50 pool with `BAAI/bge-reranker-v2-m3`, and expands the winning chunks to their full Parent Subsections.

```python
# step04_retriever.py
import json
from pathlib import Path
import numpy as np
import bm25s
from sentence_transformers import SentenceTransformer, CrossEncoder
from step03_build_index import normalize_aima_text

class AIMARetriever:
    def __init__(
        self,
        chunks_path: str = "data/processed/chunks.jsonl",
        parents_path: str = "data/processed/parents.json",
        index_dir: str = "data/index",
        embed_model_name: str = "BAAI/bge-m3",
        reranker_model_name: str = "BAAI/bge-reranker-v2-m3",
    ):
        self.chunks = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line))

        with open(parents_path, "r", encoding="utf-8") as f:
            self.parents = json.load(f)

        idx_path = Path(index_dir)
        self.bm25 = bm25s.BM25.load(str(idx_path / "bm25s_store"))
        self.dense_matrix = np.load(idx_path / "dense_embeddings.npy")

        self.embedder = SentenceTransformer(embed_model_name)
        self.reranker = CrossEncoder(reranker_model_name, max_length=512)

        # Precompute mask for core teaching text vs exercises/notes
        self.core_mask = np.array([c["section_type"] == "core_text" for c in self.chunks], dtype=bool)

    def search(
        self,
        query: str,
        pool_size: int = 50,
        final_k: int = 6,
        rrf_k: int = 60,
        include_notes_and_exercises: bool = False,
        mode: str = "hybrid_rerank",  # Options: "bm25", "dense", "hybrid_rrf", "hybrid_rerank"
    ) -> dict:
        valid_indices = set(range(len(self.chunks))) if include_notes_and_exercises else set(np.where(self.core_mask)[0])

        # 1. Lexical Search (BM25s)
        q_norm = normalize_aima_text(query)
        q_tokens = bm25s.tokenize([q_norm], stopwords="en", stemmer=None)
        raw_bm25_k = min(len(self.chunks), pool_size * 3)
        bm25_ids, _ = self.bm25.retrieve(q_tokens, k=raw_bm25_k)
        bm25_ranked = [int(idx) for idx in bm25_ids[0] if int(idx) in valid_indices][:pool_size]

        # 2. Dense Search (BGE-M3 exact dot product)
        q_vec = self.embedder.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        dense_scores = np.dot(self.dense_matrix, q_vec)
        if not include_notes_and_exercises:
            dense_scores = np.where(self.core_mask, dense_scores, -1e9)
        dense_ranked = [int(idx) for idx in np.argsort(dense_scores)[::-1][:pool_size]]

        if mode == "bm25":
            fused_pool = bm25_ranked
            selected_ids = fused_pool[:final_k]
        elif mode == "dense":
            fused_pool = dense_ranked
            selected_ids = fused_pool[:final_k]
        else:
            # 3. Reciprocal Rank Fusion (RRF)
            rrf_scores = {}
            for rank, idx in enumerate(bm25_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            for rank, idx in enumerate(dense_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

            fused_pool = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:pool_size]

            if mode == "hybrid_rrf":
                selected_ids = fused_pool[:final_k]
            else:
                # 4. Cross-Encoder Reranking on Top 50 RRF Pool
                pairs = [[query, self.chunks[idx]["contextualized_text"]] for idx in fused_pool]
                ce_scores = self.reranker.predict(pairs, batch_size=32, show_progress_bar=False)
                reranked_order = np.argsort(ce_scores)[::-1][:final_k]
                selected_ids = [fused_pool[i] for i in reranked_order]

        top_chunks = [self.chunks[idx] for idx in selected_ids]
        pool_chunks = [self.chunks[idx] for idx in fused_pool]

        # 5. Expand winning child chunks to deduplicated Parent Subsections
        expanded_parents = []
        seen_parent_ids = set()
        for ch in top_chunks:
            pid = ch["parent_id"]
            if pid not in seen_parent_ids:
                seen_parent_ids.add(pid)
                parent_obj = self.parents[pid].copy()
                parent_obj["matched_child_snippet"] = ch["raw_text"]
                expanded_parents.append(parent_obj)

        return {
            "query": query,
            "pool_chunks": pool_chunks,           # Used to compute Recall@50
            "top_chunks": top_chunks,             # Used to compute Hit@5 and MRR@5
            "parent_contexts": expanded_parents,  # Passed to LLM for generation
        }
```

---

## Step 6: Low-Variability Study Assistant & Quiz Mode (`step05_study_assistant.py`)

To prevent hallucination and enforce exact page/section provenance for studying, bind the LLM to a strict Pydantic schema with `temperature=0.0`.

```python
# step05_study_assistant.py
from pydantic import BaseModel, Field

class BookCitation(BaseModel):
    breadcrumb: str = Field(description="Exact Chapter > Section > Subsection path from context")
    pages: list[int] = Field(description="Exact page numbers where this concept appears")
    key_quote_or_formula: str = Field(description="Short verbatim quote, equation, or pseudocode line from the text")

class StudyResponse(BaseModel):
    is_answered_by_book: bool = Field(description="False if the provided AIMA sections do not contain the answer")
    explanation_markdown: str = Field(description="Clear, rigorous explanation using ONLY Russell & Norvig terminology and notation")
    citations: list[BookCitation] = Field(description="Exact provenance for every major claim")
    practice_questions: list[str] = Field(description="2-3 self-test study questions derived strictly from these sections")

STUDY_SYSTEM_PROMPT = """You are a strict study tutor for 'Artificial Intelligence: A Modern Approach' (Russell & Norvig).
RULES:
1. Rely EXCLUSIVELY on the provided Parent Subsection contexts. Do NOT introduce external definitions, external notation, or unstated assumptions.
2. Preserve Russell & Norvig's exact mathematical notation (e.g., f(n) = g(n) + h(n), Bellman updates, P(X | e)).
3. Every explanation paragraph MUST correspond to a citation with its exact breadcrumb and page numbers.
4. If the retrieved sections do not answer the user's question, set is_answered_by_book=False and state which sections were searched."""

def build_llm_user_prompt(user_query: str, parent_contexts: list[dict]) -> str:
    blocks = []
    for idx, p in enumerate(parent_contexts, start=1):
        pages_str = ", ".join(map(str, p["pages"]))
        blocks.append(
            f"=== SOURCE {idx} ===\n"
            f"BREADCRUMB: {p['breadcrumb']}\n"
            f"PAGES: {pages_str}\n"
            f"TEXT:\n{p['full_subsection_text']}\n"
        )
    sources_text = "\n".join(blocks)
    return f"STUDENT QUESTION:\n{user_query}\n\nBOOK SUBSECTIONS:\n{sources_text}"
```

---

## Step 7: The Evaluation Harness (`step06_eval_harness.py`)

This is your guarantee against endless parameter tweaking. It evaluates `Recall@50` (post-fusion) and `Hit@5` / `MRR@5` (post-reranker) by matching against the **gold subsection substring** (so changing chunk size never invalidates your test set).

```python
# step06_eval_harness.py
import json
from step04_retriever import AIMARetriever

def is_gold_match(chunk_breadcrumb: str, gold_target: str) -> bool:
    return gold_target.lower() in chunk_breadcrumb.lower()

def run_evaluation(
    retriever: AIMARetriever,
    eval_file: str = "data/eval_questions.json",
    mode: str = "hybrid_rerank",
):
    with open(eval_file, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    recall_50_hits = 0
    hit_5_hits = 0
    mrr_5_sum = 0.0
    failed_queries = []

    for item in eval_items:
        q = item["question"]
        gold_sub = item["gold_breadcrumb_substring"]

        res = retriever.search(q, pool_size=50, final_k=5, mode=mode)

        # Check Recall@50
        in_pool = any(is_gold_match(c["breadcrumb"], gold_sub) for c in res["pool_chunks"])
        if in_pool:
            recall_50_hits += 1

        # Check Hit@5 and MRR@5
        rank_found = None
        for rank, c in enumerate(res["top_chunks"][:5], start=1):
            if is_gold_match(c["breadcrumb"], gold_sub):
                rank_found = rank
                break

        if rank_found is not None:
            hit_5_hits += 1
            mrr_5_sum += 1.0 / rank_found
        else:
            failed_queries.append({
                "question": q,
                "expected": gold_sub,
                "in_top_50_pool": in_pool,
                "top_3_returned": [c["breadcrumb"] for c in res["top_chunks"][:3]],
            })

    n = len(eval_items)
    recall_50 = recall_50_hits / n
    hit_5 = hit_5_hits / n
    mrr_5 = mrr_5_sum / n

    print(f"\n=== EVAL RESULTS (mode: {mode} | N={n}) ===")
    print(f"Recall@50 : {recall_50:.3f} (Target >= 0.95)")
    print(f"Hit@5     : {hit_5:.3f} (Target >= 0.85)")
    print(f"MRR@5     : {mrr_5:.3f}")

    if failed_queries:
        print(f"\n--- FAILED QUERIES ({len(failed_queries)}) ---")
        for fq in failed_queries[:10]:
            stage_blame = "RERANKER LOST IT" if fq["in_top_50_pool"] else "RETRIEVER/TOKENIZER MISSED IT"
            print(f"[{stage_blame}] Q: {fq['question']}")
            print(f"   Expected : {fq['expected']}")
            print(f"   Got Top 3: {fq['top_3_returned']}")

    return {"recall_50": recall_50, "hit_5": hit_5, "mrr_5": mrr_5}

if __name__ == "__main__":
    ret = AIMARetriever()
    for m in ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]:
        run_evaluation(ret, mode=m)
```

---

## Step 8: Starter AIMA Evaluation Set (`data/eval_questions.json`)

Create `data/eval_questions.json` with this initial starter batch of symbol-heavy and conceptual questions, and expand it to 60 questions once all chapters are parsed:

```json
[
  {
    "question": "What condition must a heuristic h(n) satisfy for A* tree search to be optimal, and what stronger condition is required for A* graph search?",
    "gold_breadcrumb_substring": "A* Search"
  },
  {
    "question": "How does IDA* reduce memory requirements compared to regular A* search?",
    "gold_breadcrumb_substring": "Memory-Bounded Heuristic Search"
  },
  {
    "question": "Why does move ordering matter so much in alpha-beta pruning, and what is the best-case branching factor reduction?",
    "gold_breadcrumb_substring": "Alpha"
  },
  {
    "question": "How does the AC-3 algorithm enforce arc consistency in constraint satisfaction problems?",
    "gold_breadcrumb_substring": "Constraint Propagation"
  },
  {
    "question": "What makes a node d-separated from another node in a Bayesian network?",
    "gold_breadcrumb_substring": "Bayesian Networks"
  },
  {
    "question": "Explain the difference between passive reinforcement learning with TD(0) and active off-policy Q-learning.",
    "gold_breadcrumb_substring": "Reinforcement Learning"
  },
  {
    "question": "Why does greedy best-first search get stuck in loops or return suboptimal solutions?",
    "gold_breadcrumb_substring": "Greedy Best-First Search"
  },
  {
    "question": "What is the Bellman equation for utilities in a Markov decision process (MDP)?",
    "gold_breadcrumb_substring": "Value Iteration"
  }
]
```

---

## Execution Order
1. Run `step01_slice_chapters.py` on the AIMA PDF and verify that the Preface, Bibliography, and Index are excluded in `chapters_manifest.json`.
2. Run `step02_parse_and_chunk.py` with `max_chapters=3` first. Inspect `data/processed/chunks.jsonl` on Chapter 3 (*Solving Problems by Searching*) to verify that breadcrumbs include the full chapter, section, and subsection titles and that `"Exercises"` and `"Bibliographical and Historical Notes"` are tagged `"notes_or_exercises"`.
3. Once verified, run `step02_parse_and_chunk.py` with `max_chapters=None` across all chapters.
4. Run `step03_build_index.py` to build the `bm25s` and `bge-m3` indexes.
5. Expand `data/eval_questions.json` to 60 questions (40 generated across chapters + 20 natural student queries) and run `step06_eval_harness.py` across all 4 modes (`bm25`, `dense`, `hybrid_rrf`, `hybrid_rerank`) until `Recall@50` $\ge 0.95$ and `Hit@5` $\ge 0.85$.