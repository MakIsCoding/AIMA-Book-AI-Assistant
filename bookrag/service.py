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
from .retrieval.retriever import Filters, Hit, Retriever, decompose, is_comparison, split_compound
from .retrieval.store import Library

PROMPT_VERSION = "5"
MIN_RELEVANCE = 0.02  # cross-encoder probability below which we say the book does not cover it
CONTEXT_TOKENS = {"explain": 9000, "compare": 10000, "notes": 12000, "quiz": 9000}
CITE_RE = re.compile(r"\[S(\d+)\]")
# grouped citations the model sometimes writes: [S7, S10]  [S1, 2]  [S1-S3]  [S2; S4]  [S1 and S3]  [Source 3]
GROUP_CITE_RE = re.compile(
    r"\[\s*(?:S|Source\s*)\d+(?:\s*(?:,|;|-|\u2013|\u2014|and|&)\s*(?:S|Source\s*)?\d+)*\s*\]", re.I)
SENTINEL_RE = re.compile(r"\*{0,2}[ 	]*NOT[_ ]IN[_ ]BOOK[ 	]*\*{0,2}[ 	]*:?\*{0,2}[ 	]*", re.I)
CHECK_RE = re.compile(r"\n*#{1,6}\s*Check yourself\b.*", re.I | re.S)
# {{E3}} is the requested form; models sometimes write [E3] / [F5], which we accept too.
PLACEHOLDER_RE = re.compile(r"\{\{\s*([EF])(\d+)\s*\}\}|\[([EF])(\d+)\]")


TEX_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "theta": "θ",
    "lambda": "λ", "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω",
    "Delta": "Δ", "Sigma": "Σ", "Pi": "Π", "Omega": "Ω", "Theta": "Θ", "Gamma": "Γ", "Lambda": "Λ",
    "leftarrow": "←", "gets": "←", "rightarrow": "→", "to": "→", "infty": "∞", "le": "≤", "leq": "≤",
    "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠", "times": "×", "cdot": "·", "prime": "′", "pm": "±",
    "max": "max", "min": "min", "text": "", "mathrm": "", "operatorname": "", "mathit": "", "textit": "",
}
CODE_SPAN_RE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def code_span_math(text: str) -> str:
    """Math is never rendered inside `code`, so `MAX-VALUE(state, $\\alpha$, $\\beta$)` would show raw LaTeX.
    Inside code spans, turn simple $...$ math into plain symbols: `MAX-VALUE(state, α, β)`."""
    def plain(m: re.Match) -> str:
        s = re.sub(r"\\([A-Za-z]+)", lambda k: TEX_SYMBOLS.get(k.group(1), k.group(1)), m.group(1))
        return s.replace("{", "").replace("}", "").replace("\\", "")

    def span(m: re.Match) -> str:
        body = m.group(1)
        return "`" + re.sub(r"\$([^$]+)\$", plain, body) + "`" if "$" in body else m.group(0)
    return CODE_SPAN_RE.sub(span, text)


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
            subs = decompose(question) if mode == "compare" else [question]
            strategy = "multi" if len(subs) > 1 else "single"
            if len(subs) == 1 and mode in ("explain", "notes"):
                parts = split_compound(question)
                if len(parts) > 1:  # multi-part question: each part gets its own retrieval, plus the whole question
                    subs, strategy = parts + [question], "multi_part"
            # chapters named in the question: each part keeps the chapter it names; parts naming none stay
            # within the named chapters
            scope = list(dict.fromkeys(self.ret.references(question).get("chapter", [])))
            k = 12 if len(subs) > 1 or mode in ("compare", "notes", "quiz") else 8
            if len(subs) > 1:
                res = self.ret.multi_search(subs, filters, k=k, noise_floor=True, scope_chapters=scope)
            else:
                res = self.ret.search(question, filters, k=k, noise_floor=True)
            hits = res["hits"]
            retrieval = {"strategy": strategy, "subqueries": subs,
                         "timing_ms": res.get("timing_ms"), "refs": res.get("refs"),
                         "hits": [h.to_dict() for h in hits]}
            if len(subs) > 1:
                budget += 2000 * (len(subs) - 1)
        ctx = Context(retrieval=retrieval)
        top = max((h.score for h in hits), default=0.0)
        ctx.low_confidence = bool(hits) and all(h.rerank is not None for h in hits) and top < MIN_RELEVANCE and not any(h.pinned for h in hits)
        if not hits:
            ctx.low_confidence = True
            return ctx

        chosen: list[dict] = []
        used = 0
        seen: set[str] = set()

        def take(c: dict) -> None:
            nonlocal used
            if c["chunk_id"] in seen:
                return
            cost = _approx_tokens(c["text"]) + 40
            if used + cost > budget and chosen:
                return
            seen.add(c["chunk_id"])
            used += cost
            chosen.append(c)

        n_subs = len(retrieval.get("subqueries") or [])
        n_expand = 5 if n_subs > 1 else 3
        n_figs, max_figs = 0, min(8, 3 * max(1, n_subs - 1))
        for rank, h in enumerate(hits):
            take(h.chunk)
            if h.chunk["kind"] == "figure" and (rank < n_expand or h.pinned):
                # an algorithm/figure the question points at: include the prose around it, which explains it
                for c in self._neighbours(h.chunk):
                    take(c)
                continue
            if h.chunk["kind"] != "text":
                continue
            if rank < n_expand:
                # small-to-big: the passages just before and after a strong hit in the same section, so
                # definitions, proofs and arguments that run across a chunk or page break stay whole
                for c in self._neighbours(h.chunk):
                    take(c)
            if n_figs < max_figs and (rank < n_expand or (h.rerank or 0) >= 0.5):
                for c in self._figure_chunks(h.chunk):  # the pseudocode a strong passage refers to
                    if c["chunk_id"] not in seen and n_figs < max_figs:
                        take(c)
                        n_figs += 1
        # section cohesion: when several passages come from one section, fill short gaps between them
        for c in self._gap_fill(chosen):
            take(c)
        # present sources in reading order within each book (easier for the model to follow)
        chosen.sort(key=lambda c: c["chunk_id"])
        eq_ids: list[str] = []
        fig_ids: list[str] = []
        hit_ids = [h.chunk["chunk_id"] for h in hits]
        for i, c in enumerate(chosen, 1):
            meta = self.chunk_meta(c)
            meta["label"] = f"S{i}"
            meta["is_hit"] = c["chunk_id"] in hit_ids
            ctx.sources.append(meta)
        # equations/figures of the best-ranked passages first, so a cross-chapter question never loses the
        # later chapter's figures to the cap
        by_rank = sorted(chosen, key=lambda c: hit_ids.index(c["chunk_id"]) if c["chunk_id"] in hit_ids else len(hit_ids))
        for c in by_rank:
            eq_ids += [e for e in c.get("equation_ids", []) if e not in eq_ids]
            fig_ids += [f for f in c.get("figure_ids", []) if f not in fig_ids]
        for j, eid in enumerate(eq_ids[:40], 1):
            e = self.equation_payload(eid)
            if e:
                src = next((s["label"] for s in ctx.sources if eid in s["equation_ids"]), "")
                ctx.equations.append({**e, "label": f"E{j}", "source_label": src})
        for j, fid in enumerate(fig_ids[:30], 1):
            f = self.figure_payload(fid)
            if f:
                ctx.figures.append({**f, "label": f"F{j}"})
        return ctx

    def _neighbours(self, chunk: dict, max_hops: int = 3) -> list[dict]:
        """The nearest prose passage before and after `chunk` in the same section. Figures and algorithm
        blocks float between paragraphs in the PDF, so step across them (keeping them too) to reach the
        prose on the other side, e.g. 5.3.1 text -> Figure 5.7 -> 5.3.1 text."""
        book = self.lib.books[chunk["book_id"]]
        out = []
        for key in ("next_id", "prev_id"):
            cur = chunk
            for _ in range(max_hops):
                nid = cur.get(key)
                n = book.chunk_by_id.get(nid) if nid else None
                if not n or n["section_id"] != chunk["section_id"] or n["kind"] not in ("text", "equation", "figure"):
                    break
                out.append(n)
                if n["kind"] == "text":
                    break
                cur = n
        return out

    def _figure_chunks(self, chunk: dict) -> list[dict]:
        """Algorithm/figure chunks that a passage points to ("see Figure 3.11"), so the model can read the pseudocode."""
        if not hasattr(self, "_fig_chunk"):
            self._fig_chunk = {f: c for c in self.ret.chunks if c["kind"] == "figure" for f in c["figure_ids"]}
        out = []
        for fid in chunk.get("figure_ids", []):
            fc = self._fig_chunk.get(fid)
            if fc and fc["chunk_id"] != chunk["chunk_id"] and fc["chapter_number"] == chunk["chapter_number"]:
                out.append(fc)
        return out[:2]

    def _gap_fill(self, chosen: list[dict], max_gap: int = 2) -> list[dict]:
        idx = self.ret.idx_by_id
        by_sec: dict[str, list[int]] = {}
        for c in chosen:
            if c["kind"] != "section_card" and c["chunk_id"] in idx:
                by_sec.setdefault(c["section_id"], []).append(idx[c["chunk_id"]])
        out = []
        for sec, ids in by_sec.items():
            ids.sort()
            for a, b in zip(ids, ids[1:]):
                if 1 < b - a <= max_gap + 1:
                    out += [self.ret.chunks[i] for i in range(a + 1, b) if self.ret.chunks[i]["section_id"] == sec]
        return out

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

    @staticmethod
    def normalize_citations(text: str) -> str:
        """[S7, S10] -> [S7][S10];  [S1-S3] -> [S1][S2][S3];  [S1, 2] -> [S1][S2]."""
        def expand(m: re.Match) -> str:
            body = m.group(0)[1:-1]
            out: list[int] = []
            for tok in re.split(r"\s*(?:,|;|\band\b|&)\s*", body, flags=re.I):
                rng = re.match(r"\D*(\d+)\s*[-\u2013\u2014]\s*\D*(\d+)", tok)
                if rng and int(rng.group(1)) < int(rng.group(2)) <= int(rng.group(1)) + 20:
                    out += list(range(int(rng.group(1)), int(rng.group(2)) + 1))
                else:
                    out += [int(n) for n in re.findall(r"\d+", tok)]
            return "".join(f"[S{n}]" for n in dict.fromkeys(out))
        return GROUP_CITE_RE.sub(expand, text)

    @staticmethod
    def _plain(text: str) -> str:
        """One clean sentence for a notice: no markdown, no citations, no trailing quiz."""
        text = CHECK_RE.sub("", text)
        text = re.sub(r"\s*(?:\[S\d+\]|\{\{\s*[EF]\d+\s*\}\}|\[[EF]\d+\])", "", text)
        text = re.sub(r"[#*_`>]+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        m = re.match(r"(.{20,400}?[.!?])(\s|$)", text)
        return (m.group(1) if m else text[:300]).strip()

    def finalize(self, raw: str, ctx: Context) -> dict:
        """Resolve placeholders, validate citations, report which sources were used.

        Abstention: the model replies "NOT_IN_BOOK: ..." when the sources don't answer at all. That
        sentinel is never shown to the reader. A full abstention becomes a short notice (no quiz, no
        citations); a sentinel inside an otherwise good answer becomes a plain "not covered" note."""
        text = self.normalize_citations(raw.strip())
        lead = SENTINEL_RE.match(text)
        if lead:
            first, _, after = text[lead.end():].partition("\n\n")
            if len(CHECK_RE.sub("", after).strip()) < 200:  # nothing substantive besides the abstention
                return {"answer_markdown": "", "not_in_book": True,
                        "message": self._plain(first) or "The book excerpts found do not answer this question.",
                        "used_sources": [], "equations": {}, "figures": {}}
            text = f"*{self._plain(first)}*\n\n{after}"  # it abstained, then answered anyway: keep the answer
        text = SENTINEL_RE.sub("*Not covered in the passages found:* ", text)
        text = code_span_math(text)
        # a "not covered" sentence has no source to cite
        text = re.sub(r"((?:doesn't|does not) appear to be covered in (?:this|the) book\.?)(?:\s*\[S\d+\])+", r"\1", text, flags=re.I)
        labels = {s["label"] for s in ctx.sources}
        eq_map = {e["label"]: e for e in ctx.equations}
        fig_map = {f["label"]: f for f in ctx.figures}
        used_eq: dict[str, dict] = {}
        used_fig: dict[str, dict] = {}

        def sub(m: re.Match) -> str:
            kind, n = _ph(m)
            # each equation / figure is shown once, even if the model places it twice
            if kind == "E" and n in eq_map:
                if eq_map[n]["eq_id"] in used_eq:
                    return ""
                used_eq[eq_map[n]["eq_id"]] = eq_map[n]
                return f"\n\n[[eq:{eq_map[n]['eq_id']}]]\n\n"
            if kind == "F" and n in fig_map:
                if fig_map[n]["fig_id"] in used_fig:
                    return ""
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

    @staticmethod
    def detect_mode(question: str, mode: str = "explain") -> str:
        """"compare X and Y" / "difference between ..." is answered as a comparison; a question that just has
        several parts (joined by ";", "and why ...", ...) stays an explanation, answered part by part."""
        return "compare" if mode == "explain" and is_comparison(question) else mode

    def ask_stream(self, question: str, mode: str = "explain", filters: Filters | None = None,
                   api_key: str | None = None, scope_label: str = "", fresh: bool = False) -> Iterator[dict]:
        """fresh=True ("Regenerate") ignores the cached answer, writes a new one with a little more variety,
        and the new answer replaces the cached one."""
        filters = filters or Filters()
        if mode not in MODE_INSTRUCTIONS:
            raise ValueError(f"unknown mode {mode}")
        mode = self.detect_mode(question, mode)
        key = self._cache_key("ask", question, mode, filters, scope_label)
        cached = None if fresh else self.cache.get(key)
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
            for model, delta in llm.stream(system, prompt, temperature=0.6 if fresh else 0.2):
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
