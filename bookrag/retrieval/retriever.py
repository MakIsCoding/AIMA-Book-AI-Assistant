"""Hybrid retrieval: BM25 + dense (bge-m3) -> reciprocal rank fusion -> cross-encoder rerank.

Additions over a plain hybrid pipeline:
  * exact filters (books, chapters, sections, chunk kinds) applied before ranking
  * references in the query ("Equation 17.5", "Figure 3.11", "Exercise 4.2", "Section 17.2")
    pin the matching chunks to the top
  * multi-query search for cross-referencing questions: each sub-question is retrieved and
    reranked separately, then merged so every topic is represented
  * per-section caps keep one long section from crowding out the rest
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import settings
from ..index.build import dense_text
from ..index.tokenize import tokenize
from .store import Library

REF_PATTERNS = [
    ("equation", re.compile(r"\b(?:equation|eq\.?)\s*\(?((?:\d+|[A-Z])\.\d+[a-z]?)\)?", re.I)),
    ("figure", re.compile(r"\b(?:figure|fig\.?|algorithm)\s+((?:\d+|[A-Z])\.\d+)", re.I)),
    ("table", re.compile(r"\btable\s+((?:\d+|[A-Z])\.\d+)", re.I)),
    ("exercise", re.compile(r"\bexercise\s+((?:\d+|[A-Z])\.\d+)", re.I)),
    ("section", re.compile(r"\b(?:section|§)\s*((?:\d+|[A-Z])(?:\.\d+)+)", re.I)),
    ("chapter", re.compile(r"\b(?:chapter|ch\.)\s*(\d+)\b", re.I)),
]


# an algorithm name in the book's pseudocode style: capitals joined by hyphens (at least one hyphen)
ALGO_RE = re.compile(r"(?<![\w-])[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+(?![\w-])")


@dataclass
class Hit:
    chunk: dict
    score: float  # final score used for ordering (rerank prob when reranked, else rrf)
    rrf: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank: float | None = None
    pinned: bool = False
    subquery: str = ""

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk["chunk_id"], "score": round(float(self.score), 4), "rrf": round(self.rrf, 5),
            "bm25_rank": self.bm25_rank, "dense_rank": self.dense_rank,
            "rerank": None if self.rerank is None else round(float(self.rerank), 4),
            "pinned": self.pinned, "subquery": self.subquery,
        }


@dataclass
class Filters:
    books: list[str] = field(default_factory=list)
    chapters: list[str] = field(default_factory=list)  # chapter numbers, e.g. ["17", "A"]
    sections: list[str] = field(default_factory=list)  # section ids; includes descendants
    kinds: list[str] = field(default_factory=list)  # chunk kinds: text, exercise, figure, equation, section_card
    include_notes: bool = True  # bibliographical/historical notes
    include_exercises: bool = True


class Retriever:
    def __init__(self, library: Library, load_models: bool = True):
        import bm25s

        self.lib = library
        self.chunks: list[dict] = []
        self.book_slices: dict[str, slice] = {}
        self.bm25: dict[str, "bm25s.BM25"] = {}
        mats = []
        for bid, book in library.books.items():
            start = len(self.chunks)
            self.chunks.extend(book.chunks)
            self.book_slices[bid] = slice(start, len(self.chunks))
            self.bm25[bid] = bm25s.BM25.load(str(book.dir / "index" / "bm25"))
            mat = np.load(book.dir / "index" / "dense.npy").astype(np.float32)
            if mat.shape[0] != len(book.chunks):
                raise RuntimeError(f"{bid}: dense index has {mat.shape[0]} rows for {len(book.chunks)} chunks; rebuild the index.")
            mats.append(mat)
        self.dense = np.vstack(mats)
        self.idx_by_id = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.embedder = None
        self.reranker = None
        if load_models:
            self.load_models()

    def load_models(self) -> None:
        from sentence_transformers import CrossEncoder, SentenceTransformer

        device = settings.resolve_device()
        self.embedder = SentenceTransformer(settings.embed_model, device=device)
        self.reranker = CrossEncoder(settings.rerank_model, max_length=settings.rerank_max_length, device=device)
        if device == "cuda" and settings.fp16:
            self.embedder.half()
            self.reranker.model.half()

    # ------------------------------------------------------------ helpers
    def _mask(self, f: Filters) -> np.ndarray:
        n = len(self.chunks)
        mask = np.ones(n, dtype=bool)
        if f.books:
            mask[:] = False
            for b in f.books:
                if b in self.book_slices:
                    mask[self.book_slices[b]] = True
        sec_prefixes = tuple(f.sections)
        for i, c in enumerate(self.chunks):
            if not mask[i]:
                continue
            if f.chapters and c["chapter_number"] not in f.chapters:
                mask[i] = False
            elif sec_prefixes and not (c["section_id"] in sec_prefixes or c["section_id"].startswith(tuple(s + "." for s in sec_prefixes))):
                mask[i] = False
            elif f.kinds and c["kind"] not in f.kinds:
                mask[i] = False
            elif not f.include_notes and c["section_kind"] == "notes":
                mask[i] = False
            elif not f.include_exercises and (c["kind"] == "exercise" or c["section_kind"] == "exercises"):
                mask[i] = False
        return mask

    def references(self, query: str) -> dict[str, list[str]]:
        refs: dict[str, list[str]] = {}
        for kind, rx in REF_PATTERNS:
            for m in rx.finditer(query):
                refs.setdefault(kind, []).append(m.group(1))
        # pseudocode names written the book's way (ALPHA-BETA-SEARCH, Q-LEARNING-AGENT): pin the defining figure
        algos = [m.group(0) for m in ALGO_RE.finditer(query)]
        if algos:
            refs["algorithm"] = list(dict.fromkeys(algos))
        return refs

    def _pinned(self, refs: dict[str, list[str]], mask: np.ndarray) -> list[int]:
        out: list[int] = []
        for i, c in enumerate(self.chunks):
            if not mask[i]:
                continue
            for num in refs.get("equation", []):
                if any(e.split(":eq:")[-1].split("@")[0] == num for e in c["equation_ids"]) and c["kind"] != "section_card":
                    out.append(i)
            for num in refs.get("figure", []) + refs.get("table", []):
                if c["kind"] == "figure" and any(f.split(":")[-1].split("@")[0] == num for f in c["figure_ids"]):
                    out.append(i)
            for num in refs.get("exercise", []):
                if c["kind"] == "exercise" and re.match(rf"^\s*{re.escape(num)}\b", c["text"]):
                    out.append(i)
            for num in refs.get("section", []):
                if c["section_id"].endswith(":" + num) and c["ordinal"] in (0, 1):
                    out.append(i)
            if c["kind"] == "figure" and refs.get("algorithm"):
                text = re.sub(r"\s+", "", c["text"])
                if any(f"function{name}(" in text for name in refs["algorithm"]):
                    out.append(i)
        return list(dict.fromkeys(out))[:6]

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    # ------------------------------------------------------------ search
    def _drop_noise(self, ordered: list[int], rr: dict[int, float], pinned: list[int]) -> list[int]:
        """Section/chapter cohesion: when the query has clearly relevant passages, drop weak passages
        from chapters none of the strong passages come from, so they don't take context slots."""
        top = max(rr.values())
        if top < 0.5:
            return ordered
        strong_chapters = {self.chunks[i]["chapter_number"] for i, p in rr.items() if p >= 0.5}
        out = []
        for i in ordered:
            p = rr.get(i, 0.0)
            if i in pinned or p >= 0.15 or (p >= 0.02 and self.chunks[i]["chapter_number"] in strong_chapters):
                out.append(i)
        return out

    def search(self, query: str, filters: Filters | None = None, k: int = 8, pool: int = 60, rerank: bool = True,
               max_per_section: int = 2, rrf_k: int = 60, noise_floor: bool = False) -> dict:
        t0 = time.perf_counter()
        f = filters or Filters()
        refs = self.references(query)
        if refs.get("chapter") and not f.chapters and not f.sections:
            f = Filters(**{**f.__dict__, "chapters": refs["chapter"]})
        mask = self._mask(f)
        if not mask.any():
            return {"query": query, "hits": [], "refs": refs, "timing_ms": 0}

        # BM25 over every book, scored on the full corpus so filters are exact
        q_tokens = tokenize(query)
        bm25_scores = np.zeros(len(self.chunks), dtype=np.float32)
        if q_tokens:
            for bid, sl in self.book_slices.items():
                if mask[sl].any():
                    bm25_scores[sl] = self.bm25[bid].get_scores(q_tokens)
        bm25_scores[~mask] = -1
        bm25_order = [int(i) for i in np.argsort(-bm25_scores)[:pool] if bm25_scores[i] > 0]

        q_vec = self.embed([query])[0]
        dense_scores = self.dense @ q_vec
        dense_scores[~mask] = -9
        dense_order = [int(i) for i in np.argsort(-dense_scores)[:pool]]

        rrf: dict[int, float] = {}
        bm25_rank = {i: r for r, i in enumerate(bm25_order, 1)}
        dense_rank = {i: r for r, i in enumerate(dense_order, 1)}
        for ranks in (bm25_rank, dense_rank):
            for i, r in ranks.items():
                rrf[i] = rrf.get(i, 0.0) + 1.0 / (rrf_k + r)
        pinned = self._pinned(refs, mask)
        fused = sorted(rrf, key=lambda i: -rrf[i])
        candidates = list(dict.fromkeys(pinned + fused))[: max(pool, len(pinned))]
        t1 = time.perf_counter()

        rr: dict[int, float] = {}
        if rerank and self.reranker is not None and candidates:
            top = candidates[: settings.rerank_pool]
            scores = self.reranker.predict([(query, dense_text(self.chunks[i])) for i in top], batch_size=16,
                                           show_progress_bar=False)
            # the cross-encoder returns logits; map to probabilities so scores are comparable across queries
            rr = {i: float(1.0 / (1.0 + np.exp(-float(s)))) for i, s in zip(top, scores)}
        t2 = time.perf_counter()

        def final(i: int) -> float:
            if i in pinned:
                return 10.0 + (rr.get(i, 0.0))
            if rr:  # anything the cross-encoder did not score ranks below everything it did
                return rr[i] if i in rr else rrf.get(i, 0.0) - 1.0
            return rrf.get(i, 0.0)

        ordered = sorted(candidates, key=lambda i: -final(i))
        if noise_floor and rr:
            ordered = self._drop_noise(ordered, rr, pinned)
        hits: list[Hit] = []
        per_section: dict[str, int] = {}
        for i in ordered:
            c = self.chunks[i]
            if per_section.get(c["section_id"], 0) >= max_per_section and i not in pinned:
                continue
            per_section[c["section_id"]] = per_section.get(c["section_id"], 0) + 1
            hits.append(Hit(chunk=c, score=final(i), rrf=rrf.get(i, 0.0), bm25_rank=bm25_rank.get(i),
                            dense_rank=dense_rank.get(i), rerank=rr.get(i), pinned=i in pinned, subquery=query))
            if len(hits) >= k:
                break
        return {
            "query": query, "hits": hits, "refs": refs,
            "timing_ms": {"retrieve": round((t1 - t0) * 1000), "rerank": round((t2 - t1) * 1000)},
            "top_score": hits[0].score if hits else 0.0,
        }

    def multi_search(self, queries: list[str], filters: Filters | None = None, k: int = 10, per_query: int = 5,
                     noise_floor: bool = False, guaranteed: int = 2, scope_chapters: list[str] | None = None) -> dict:
        """Retrieve each sub-question separately, then merge with reciprocal rank fusion.
        The top `guaranteed` passages of every sub-question are always kept, so each part of a
        multi-part question gets its own evidence even when another part dominates the scores."""
        if len(queries) == 1:
            return self.search(queries[0], filters, k=k, noise_floor=noise_floor)
        base = filters or Filters()

        def sub_filters(q: str) -> Filters:
            # a part that names its chapter ("in Chapter 21, ...") is searched in that chapter (search() does
            # this itself); a part that names none stays within the chapters the whole question names
            if scope_chapters and not base.chapters and not base.sections and not self.references(q).get("chapter"):
                return Filters(**{**base.__dict__, "chapters": list(scope_chapters)})
            return base

        results = [self.search(q, sub_filters(q), k=per_query, noise_floor=noise_floor) for q in queries]
        fused: dict[str, float] = {}
        best: dict[str, Hit] = {}
        for res in results:
            for r, h in enumerate(res["hits"], 1):
                cid = h.chunk["chunk_id"]
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + r)
                if cid not in best or h.score > best[cid].score:
                    best[cid] = h
        must: list[str] = []
        for rank in range(guaranteed):  # interleave so no sub-question loses its best passages
            for res in results:
                if rank < len(res["hits"]):
                    must.append(res["hits"][rank].chunk["chunk_id"])
        order = list(dict.fromkeys(must + sorted(fused, key=lambda c: -fused[c])))
        merged = [best[c] for c in order][: max(k, len(set(must)))]
        return {
            "query": " | ".join(queries), "hits": merged, "refs": {}, "subqueries": queries,
            "timing_ms": {"retrieve": sum(r["timing_ms"]["retrieve"] for r in results if isinstance(r["timing_ms"], dict)),
                          "rerank": sum(r["timing_ms"]["rerank"] for r in results if isinstance(r["timing_ms"], dict))},
            "top_score": min((r.get("top_score", 0.0) for r in results), default=0.0),
            "sub_top": [r.get("top_score", 0.0) for r in results],
        }


COMPARE_RE = [
    re.compile(r"(?:compare|contrast)\s+(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(.+?)[?.]?$", re.I),
    re.compile(r"difference[s]?\s+between\s+(.+?)\s+and\s+(.+?)[?.]?$", re.I),
    re.compile(r"(?:relationship|relation|connection|link)\s+between\s+(.+?)\s+and\s+(.+?)[?.]?$", re.I),
    re.compile(r"how\s+(?:does|do|is|are)\s+(.+?)\s+(?:relate[sd]?|connect(?:ed)?|compare[sd]?)\s+(?:to|with)\s+(.+?)[?.]?$", re.I),
    re.compile(r"^(.+?)\s+(?:vs\.?|versus)\s+(.+?)[?.]?$", re.I),
]


def is_comparison(question: str) -> bool:
    """True for "compare X and Y" / "difference between X and Y" style questions (answered as a comparison)."""
    return any(rx.search(question.strip()) for rx in COMPARE_RE)


def decompose(question: str) -> list[str]:
    """Split cross-referencing questions into per-topic sub-queries (no LLM call needed)."""
    q = question.strip()
    parts = [p.strip() for p in re.split(r"\n+|;\s+", q) if p.strip()]
    if len(parts) > 1:
        return parts[:5] + ([q] if len(parts) <= 4 else [])
    for rx in COMPARE_RE:
        m = rx.search(q)
        if m:
            a, b = m.group(1).strip(" ,"), m.group(2).strip(" ,")
            subs = [a, b]
            more = re.split(r",\s*|\s+and\s+", a)
            if len(more) > 1:
                subs = [s for s in more if s] + [b]
            return [s for s in subs if len(s) > 2][:4] + [q]
    return [q]


# Clause boundaries in multi-part questions: a second question mark, "whereas", "; ", or
# ", and why/how/what ..." style joins. Splitting lets each part get its own retrieval.
CLAUSE_RE = re.compile(
    r"\?\s+(?=\S)|\n+"
    r"|,?\s+whereas\s+|,\s+while\s+"
    r"|;\s+"
    r"|,?\s+(?:and|but)\s+(?:also\s+)?(?=(?:what|why|how|when|where|which|who|whom|whose|does|do|did|is|are|was|were|can|could|should|would|will)\s)",
    re.I,
)
_CONTENT = re.compile(r"[A-Za-z][A-Za-z0-9*'-]+")


def split_compound(question: str, max_parts: int = 4) -> list[str]:
    """Split a multi-part question into its parts (no LLM). Returns [question] when it is a single ask."""
    q = question.strip()
    parts = [re.sub(r"^(?:and|but|also)\s+", "", p.strip(" ,;"), flags=re.I) for p in CLAUSE_RE.split(q)
             if p and p.strip(" ,;")]
    merged: list[str] = []
    for p in parts:
        if merged and len(_CONTENT.findall(p)) < 4:  # too short to stand alone: keep with the previous part
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    if len(merged) < 2:
        return [q]
    if len(merged) > max_parts:
        merged = merged[: max_parts - 1] + [" ".join(merged[max_parts - 1:])]
    return merged
