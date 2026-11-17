"""Study service: retrieval -> grounded context -> Gemini -> verified, fully-cited payload."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

from .config import settings
from .llm.gemini import Gemini, LLMNotConfigured, QuotaExhausted
from .llm.prompts import BASE_RULES, MODE_INSTRUCTIONS, QUIZ_INSTRUCTIONS, QUIZ_SCHEMA, render_sources
from .retrieval.retriever import Filters, Hit, Retriever, decompose
from .retrieval.store import Library

PROMPT_VERSION = "3"
MIN_RELEVANCE = 0.02  # cross-encoder probability below which we say the book does not cover it
CONTEXT_TOKENS = {"explain": 7000, "compare": 9000, "notes": 12000, "quiz": 9000}
CITE_RE = re.compile(r"\[S(\d+)\]")
# {{E3}} is the requested form; models sometimes write [E3] / [F5], which we accept too.
PLACEHOLDER_RE = re.compile(r"\{\{\s*([EF])(\d+)\s*\}\}|\[([EF])(\d+)\]")


def _ph(m: re.Match) -> tuple[str, str]:
    kind = m.group(1) or m.group(3)
    return kind, kind + (m.group(2) or m.group(4))


@dataclass
class Context:
    sources: list[dict] = field(default_factory=list)  # each: label, chunk_id, header, text, meta...
    equations: list[dict] = field(default_factory=list)
    figures: list[dict] = field(default_factory=list)
    retrieval: dict = field(default_factory=dict)
    low_confidence: bool = False


class AnswerCache:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS answers (k TEXT PRIMARY KEY, created REAL, payload TEXT)")
        self.lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT payload FROM answers WHERE k=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, payload: dict) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO answers VALUES (?,?,?)", (key, time.time(), json.dumps(payload)))
            self.db.commit()


def _approx_tokens(text: str) -> int:
    return len(text) // 4


class StudyService:
    def __init__(self, library: Library, retriever: Retriever):
        self.lib = library
        self.ret = retriever
        self.cache = AnswerCache(settings.cache_db)
        self.fingerprint = hashlib.sha256(
            "".join(b.meta.get("source_sha256", "") + str(len(b.chunks)) for b in library.books.values()).encode()
        ).hexdigest()[:12]

    # ------------------------------------------------------------ metadata
    def chunk_meta(self, chunk: dict) -> dict:
        book = self.lib.books[chunk["book_id"]]
        sec = book.sections.get(chunk["section_id"], {})
        chap = book.sections.get(f"{book.book_id}:{chunk['chapter_number']}", {})
        return {
            "chunk_id": chunk["chunk_id"],
            "book": book.citation(),
            "part": sec.get("part", ""),
            "chapter": {"number": chap.get("number", ""), "title": chap.get("title", "")},
            "section": {"id": sec.get("section_id"), "number": sec.get("number", ""), "title": sec.get("title", ""),
                        "path": sec.get("path", []), "kind": sec.get("kind", "")},
            "pages": chunk["pages"],
            "kind": chunk["kind"],
            "ordinal": chunk["ordinal"],
            "siblings": chunk["siblings"],
            "key_terms": chunk.get("key_terms", []),
            "equation_ids": chunk.get("equation_ids", []),
            "figure_ids": chunk.get("figure_ids", []),
            "header": chunk["header"],
            "text": chunk["text"],
        }

    def equation_payload(self, eq_id: str) -> dict | None:
        e = self.lib.equation(eq_id)
        if not e:
            return None
        sec = self.lib.section(e["section_id"]) or {}
        return {**e, "section_title": sec.get("title", ""), "section_number": sec.get("number", ""),
                "image_url": f"/api/books/{e['book_id']}/asset/{e['image']}" if e.get("image") else ""}

    def figure_payload(self, fig_id: str) -> dict | None:
        f = self.lib.figure(fig_id)
        if not f:
            return None
        sec = self.lib.section(f["section_id"]) or {}
        return {**f, "section_title": sec.get("title", ""), "section_number": sec.get("number", ""),
                "image_url": f"/api/books/{f['book_id']}/asset/{f['image']}" if f.get("image") else ""}

    # ------------------------------------------------------------ retrieval
    def build_context(self, question: str, mode: str, filters: Filters) -> Context:
        budget = CONTEXT_TOKENS.get(mode, 7000)
        if mode == "notes" and (filters.sections or filters.chapters) and not question.strip():
            hits = self._scope_walk(filters, budget)
            retrieval = {"strategy": "section_walk", "hits": [h.to_dict() for h in hits]}
        elif mode == "quiz" and not question.strip():
            hits = self._scope_sample(filters, 14)
            retrieval = {"strategy": "scope_sample", "hits": [h.to_dict() for h in hits]}
        else:
            subs = decompose(question) if mode in ("compare", "explain") else [question]
            if mode == "compare" and len(subs) == 1:
                subs = [question]
            k = 12 if len(subs) > 1 or mode in ("compare", "notes", "quiz") else 8
            res = self.ret.multi_search(subs, filters, k=k) if len(subs) > 1 else self.ret.search(question, filters, k=k)
            hits = res["hits"]
            retrieval = {"strategy": "multi" if len(subs) > 1 else "single", "subqueries": subs,
                         "timing_ms": res.get("timing_ms"), "refs": res.get("refs"),
                         "hits": [h.to_dict() for h in hits]}
        ctx = Context(retrieval=retrieval)
        top = max((h.score for h in hits), default=0.0)
        ctx.low_confidence = bool(hits) and all(h.rerank is not None for h in hits) and top < MIN_RELEVANCE and not any(h.pinned for h in hits)
        if not hits:
            ctx.low_confidence = True
            return ctx

        chosen: list[dict] = []
        used = 0
        seen: set[str] = set()
        for rank, h in enumerate(hits):
            group = [h.chunk]
            if rank < 3 and h.chunk["kind"] == "text":  # small-to-big: neighbours of the best hits
                book = self.lib.books[h.chunk["book_id"]]
                for nid in (h.chunk.get("prev_id"), h.chunk.get("next_id")):
                    if nid and nid in book.chunk_by_id:
                        group.append(book.chunk_by_id[nid])
            for c in group:
                if c["chunk_id"] in seen:
                    continue
                cost = _approx_tokens(c["text"]) + 40
                if used + cost > budget and chosen:
                    continue
                seen.add(c["chunk_id"])
                used += cost
                chosen.append(c)
        # present sources in reading order within each book (easier for the model to follow)
        chosen.sort(key=lambda c: c["chunk_id"])
        eq_ids: list[str] = []
        fig_ids: list[str] = []
        for i, c in enumerate(chosen, 1):
            meta = self.chunk_meta(c)
            meta["label"] = f"S{i}"
            meta["is_hit"] = any(h.chunk["chunk_id"] == c["chunk_id"] for h in hits)
            ctx.sources.append(meta)
            eq_ids += [e for e in c.get("equation_ids", []) if e not in eq_ids]
            fig_ids += [f for f in c.get("figure_ids", []) if f not in fig_ids]
        for j, eid in enumerate(eq_ids[:40], 1):
            e = self.equation_payload(eid)
            if e:
                src = next((s["label"] for s in ctx.sources if eid in s["equation_ids"]), "")
                ctx.equations.append({**e, "label": f"E{j}", "source_label": src})
        for j, fid in enumerate(fig_ids[:20], 1):
            f = self.figure_payload(fid)
            if f:
                ctx.figures.append({**f, "label": f"F{j}"})
        return ctx

    def _scope_chunks(self, filters: Filters, cards: bool = False) -> list[dict]:
        mask = self.ret._mask(filters)
        kinds = ("text", "figure", "equation") + (("section_card",) if cards else ())
        return [c for i, c in enumerate(self.ret.chunks) if mask[i] and c["kind"] in kinds and c["section_kind"] != "notes"]

    def _scope_walk(self, filters: Filters, budget: int) -> list[Hit]:
        """Cover a whole chapter/section within budget: overview cards first, then the opening
        passages of every subsection, then deeper passages, round-robin, in reading order."""
        chunks = [c for c in self._scope_chunks(filters, cards=True) if c["section_kind"] != "exercises"]
        by_sec: dict[str, list[dict]] = {}
        for c in chunks:
            by_sec.setdefault(c["section_id"], []).append(c)
        picked: list[dict] = []
        used = 0
        depth = 0
        while used < budget and any(len(v) > depth for v in by_sec.values()):
            for v in by_sec.values():
                if depth < len(v):
                    cost = _approx_tokens(v[depth]["text"]) + 40
                    if used + cost <= budget:
                        picked.append(v[depth])
                        used += cost
            depth += 1
        picked.sort(key=lambda c: c["chunk_id"])
        return [Hit(chunk=c, score=1.0) for c in picked]

    def _scope_sample(self, filters: Filters, n: int) -> list[Hit]:
        chunks = [c for c in self._scope_chunks(filters) if c["kind"] == "text" and c["n_tokens"] > 80
                  and c["section_kind"] == "core"]
        if len(chunks) <= n:
            picked = chunks
        else:  # spread evenly across the scope so a quiz covers all of it
            step = len(chunks) / n
            picked = [chunks[int(i * step + random.random() * step * 0.8)] for i in range(n)]
        return [Hit(chunk=c, score=1.0) for c in picked]

    # ------------------------------------------------------------ answers
    def _cache_key(self, kind: str, question: str, mode: str, filters: Filters, extra: str = "") -> str:
        norm = re.sub(r"\s+", " ", question.strip().lower())
        raw = json.dumps([PROMPT_VERSION, self.fingerprint, kind, mode, norm, filters.__dict__, extra], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _prompt(self, question: str, mode: str, ctx: Context, scope_label: str) -> tuple[str, str]:
        system = BASE_RULES + "\n" + MODE_INSTRUCTIONS[mode]
        q = question.strip() or f"Write study notes for: {scope_label}"
        prompt = render_sources(ctx.sources, ctx.equations, ctx.figures) + f"\n\nSTUDENT REQUEST ({mode}):\n{q}"
        return system, prompt

    def finalize(self, raw: str, ctx: Context) -> dict:
        """Resolve placeholders, validate citations, report which sources were used."""
        text = raw.strip()
        if text.startswith("NOT_IN_BOOK"):
            return {"answer_markdown": "", "not_in_book": True,
                    "message": text.split(":", 1)[-1].strip() or "The book excerpts found do not answer this question.",
                    "used_sources": [], "equations": {}, "figures": {}}
        labels = {s["label"] for s in ctx.sources}
        eq_map = {e["label"]: e for e in ctx.equations}
        fig_map = {f["label"]: f for f in ctx.figures}
        used_eq: dict[str, dict] = {}
        used_fig: dict[str, dict] = {}

        def sub(m: re.Match) -> str:
            kind, n = _ph(m)
            if kind == "E" and n in eq_map:
                used_eq[eq_map[n]["eq_id"]] = eq_map[n]
                return f"\n\n[[eq:{eq_map[n]['eq_id']}]]\n\n"
            if kind == "F" and n in fig_map:
                used_fig[fig_map[n]["fig_id"]] = fig_map[n]
                return f"\n\n[[fig:{fig_map[n]['fig_id']}]]\n\n"
            return ""

        text = PLACEHOLDER_RE.sub(sub, text)
        dropped = sorted({f"S{m.group(1)}" for m in CITE_RE.finditer(text) if f"S{m.group(1)}" not in labels})
        text = CITE_RE.sub(lambda m: m.group(0) if f"S{m.group(1)}" in labels else "", text)
        used = list(dict.fromkeys(f"S{m.group(1)}" for m in CITE_RE.finditer(text)))
        text = re.sub(r"\n{3,}", "\n\n", text)
        return {"answer_markdown": text, "not_in_book": False, "used_sources": used,
                "dropped_citations": dropped, "equations": used_eq, "figures": used_fig}

    def _sources_payload(self, ctx: Context) -> list[dict]:
        return [{k: v for k, v in s.items()} for s in ctx.sources]

    def ask_stream(self, question: str, mode: str = "explain", filters: Filters | None = None,
                   api_key: str | None = None, scope_label: str = "") -> Iterator[dict]:
        filters = filters or Filters()
        if mode not in MODE_INSTRUCTIONS:
            raise ValueError(f"unknown mode {mode}")
        if mode == "explain" and len(decompose(question)) > 1:
            mode = "compare"  # "compare X and Y" / "difference between ..." detected automatically
        key = self._cache_key("ask", question, mode, filters, scope_label)
        cached = self.cache.get(key)
        if cached:
            yield {"type": "sources", "sources": cached["sources"], "retrieval": cached.get("retrieval", {}), "mode": mode}
            yield {"type": "done", **cached["result"], "cached": True, "model": cached.get("model")}
            return
        ctx = self.build_context(question, mode, filters)
        yield {"type": "sources", "sources": self._sources_payload(ctx), "retrieval": ctx.retrieval, "mode": mode}
        if ctx.low_confidence:
            result = {"answer_markdown": "", "not_in_book": True, "used_sources": [], "equations": {}, "figures": {},
                      "message": "This doesn't appear to be covered in the book. The closest passages are listed as sources."}
            yield {"type": "done", **result, "cached": False, "model": None}
            return
        try:
            llm = Gemini(api_key=api_key)
        except LLMNotConfigured:
            yield {"type": "done", "answer_markdown": "", "not_in_book": False, "used_sources": [], "equations": {},
                   "figures": {}, "retrieval_only": True, "model": None,
                   "message": "No AI key is configured, so here are the most relevant passages from the book."}
            return
        system, prompt = self._prompt(question, mode, ctx, scope_label)
        chunks: list[str] = []
        model = None
        try:
            for model, delta in llm.stream(system, prompt):
                if model == Gemini.RESET:
                    chunks.clear()
                    yield {"type": "reset"}
                    continue
                chunks.append(delta)
                yield {"type": "delta", "text": delta}
        except QuotaExhausted:
            yield {"type": "done", "answer_markdown": "", "not_in_book": False, "used_sources": [], "equations": {},
                   "figures": {}, "retrieval_only": True, "model": None, "quota_exhausted": True,
                   "message": "The free AI quota is used up for now, so here are the most relevant passages from the book. "
                              "You can add your own Gemini key in Settings to keep going."}
            return
        result = self.finalize("".join(chunks), ctx)
        if not result["not_in_book"] and result["answer_markdown"]:
            self.cache.put(key, {"sources": self._sources_payload(ctx), "retrieval": ctx.retrieval,
                                 "result": result, "model": model})
        yield {"type": "done", **result, "cached": False, "model": model}

    # ------------------------------------------------------------ quiz
    def quiz(self, topic: str, filters: Filters, n: int = 8, types: list[str] | None = None,
             difficulty: str = "mixed", api_key: str | None = None) -> dict:
        types = types or ["mcq", "true_false", "short"]
        key = self._cache_key("quiz", topic, "quiz", filters, f"{n}|{','.join(types)}|{difficulty}|{random.random() if not topic else ''}")
        cached = self.cache.get(key)
        if cached:
            return {**cached, "cached": True}
        ctx = self.build_context(topic, "quiz", filters)
        if ctx.low_confidence or not ctx.sources:
            return {"questions": [], "sources": self._sources_payload(ctx), "not_in_book": True,
                    "message": "The book doesn't seem to cover that topic."}
        llm = Gemini(api_key=api_key)
        system = BASE_RULES + "\n" + QUIZ_INSTRUCTIONS.format(n=n, types=", ".join(types), difficulty=difficulty)
        prompt = render_sources(ctx.sources, ctx.equations, ctx.figures) + f"\n\nQUIZ TOPIC: {topic or 'the sources above'}"
        res = llm.generate(system, prompt, json_schema=QUIZ_SCHEMA, temperature=0.4, max_tokens=8192)
        data = json.loads(res.text)
        labels = {s["label"] for s in ctx.sources}
        eq_map = {e["label"]: e for e in ctx.equations}
        used_eq: dict[str, dict] = {}
        questions = []
        for q in data.get("questions", []):
            q["sources"] = [s for s in q.get("sources", []) if s in labels]
            if not q["sources"]:
                continue  # unsupported question: drop rather than risk content from outside the book
            for fld in ("question", "explanation", "answer"):
                def sub(m):
                    kind, lbl = _ph(m)
                    if kind == "E" and lbl in eq_map:
                        used_eq[eq_map[lbl]["eq_id"]] = eq_map[lbl]
                        return f"[[eq:{eq_map[lbl]['eq_id']}]]"
                    return ""
                q[fld] = PLACEHOLDER_RE.sub(sub, q.get(fld, ""))
            if q["type"] == "mcq" and (len(q.get("options", [])) < 2 or q["answer"] not in q["options"]):
                # tolerate "B" or "B) ..." style answers
                opts = q.get("options", [])
                letter = q["answer"].strip()[:1].upper()
                if opts and letter in "ABCD"[: len(opts)]:
                    q["answer"] = opts["ABCD".index(letter)]
                else:
                    continue
            questions.append(q)
        out = {"questions": questions, "sources": self._sources_payload(ctx), "equations": used_eq,
               "model": res.model, "not_in_book": False}
        if questions:
            self.cache.put(key, out)
        return out

    def book_exercises(self, filters: Filters, limit: int = 30) -> list[dict]:
        mask = self.ret._mask(Filters(**{**filters.__dict__, "kinds": ["exercise"]}))
        return [self.chunk_meta(c) for i, c in enumerate(self.ret.chunks) if mask[i]][:limit]
