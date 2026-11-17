"""Section-aware chunking with full provenance on every chunk.

Rules
  * a chunk never crosses a section boundary, and carries "part k of n" for its section
  * equations, algorithms and figures are atomic; an equation stays with the sentence that
    introduces it ("... is given by") and the one that explains it ("where ...")
  * each exercise is its own chunk (test-making needs them one by one)
  * every chapter and top-level section also gets a "section card": its title, the book's
    chapter blurb, subsection list, key terms and numbered equations, so overview questions
    ("what does chapter 17 cover?") retrieve something meaningful
  * each chunk's header (book > part > chapter > section path, pages) is indexed in both
    BM25 and the dense embedding, so a chunk is findable by its location as well as content
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Callable

from ..schema import Block, BookMeta, Chunk, Equation, Figure, PageRef, Section

FIG_REF_RE = re.compile(r"\b(Figure|Fig\.|Table)\s+((?:\d+|[A-Z])\.\d+)")
EQ_REF_RE = re.compile(r"\bEquations?\s+\(?((?:\d+|[A-Z])\.\d+[a-z]?)\)?")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(“\"])")


def page_span(pages: list[PageRef]) -> str:
    labels = list(dict.fromkeys(p.label for p in pages))
    if not labels:
        return ""
    return f"p. {labels[0]}" if len(labels) == 1 else f"pp. {labels[0]}–{labels[-1]}"


class Chunker:
    def __init__(self, book: BookMeta, sections: list[Section], blocks: list[Block], equations: list[Equation],
                 figures: list[Figure], count_tokens: Callable[[str], int], target: int = 320, max_tokens: int = 440):
        self.book = book
        self.sections = {s.section_id: s for s in sections}
        self.order = [s.section_id for s in sections]
        self.blocks = blocks
        self.eqs = {e.eq_id: e for e in equations}
        self.figs = {f.fig_id: f for f in figures}
        self.fig_by_num = {f.number: f.fig_id for f in figures}
        self.eq_by_num = {e.number: e.eq_id for e in equations if e.number}
        self.count = count_tokens
        self.target = target
        self.max_tokens = max_tokens

    # -------------------------------------------------------------- labels
    def book_label(self) -> str:
        b = self.book
        ed = f" ({b.edition} ed.)" if b.edition else ""
        return f"{b.title}{ed}"

    def location(self, sec: Section, card: bool = False) -> str:
        chap = self.sections.get(f"{self.book.book_id}:{sec.chapter_number}") if sec.chapter_number else None
        parts = []
        if sec.part:
            parts.append(f"Part {sec.part}")
        if chap and chap.level == 1 and chap.number:
            word = "Appendix" if chap.kind == "appendix" else "Chapter"
            parts.append(f"{word} {chap.number} {chap.title}")
            if len(sec.path) > 1:
                parts.append(" > ".join(sec.path[1:]))
            elif not card:
                parts.append("Introduction")
        else:
            parts.append(" > ".join(sec.path))
        return " | ".join(p for p in parts if p)

    def header(self, sec: Section, pages: list[PageRef], ordinal: int, siblings: int, kind: str) -> str:
        tail = f"part {ordinal} of {siblings}" if siblings > 1 else ""
        label = {"exercise": "Exercise", "figure": "Figure/Algorithm", "section_card": "Section overview",
                 "equation": "Equation"}.get(kind, "")
        bits = [self.book_label(), self.location(sec, card=kind == "section_card"), page_span(pages), label, tail]
        return " | ".join(b for b in bits if b)

    # -------------------------------------------------------------- rendering
    def render_block(self, b: Block) -> str:
        if b.kind == "equation" and b.ref_id in self.eqs:
            e = self.eqs[b.ref_id]
            tag = f" \\tag{{{e.number}}}" if e.number else ""
            return f"$$\n{e.latex}{tag}\n$$"  # own lines: Markdown renders it as display math
        if b.kind in ("algorithm", "figure", "table") and b.ref_id in self.figs:
            f = self.figs[b.ref_id]
            word = "Table" if f.kind == "table" else "Figure"
            body = f"[{word} {f.number}] {f.caption}"
            if f.text:
                body += "\n```\n" + f.text + "\n```"
            return body
        if b.kind == "list_item":
            return "- " + b.text.lstrip("•◦▪– ").strip()
        if b.kind == "footnote":  # rendered as a small note in the reader
            m = re.match(r"Footnote (\d+):\s*(.*)", b.text, re.S)
            return f"> **Note {m.group(1)}.** {m.group(2)}" if m else f"> {b.text}"
        return b.text

    # -------------------------------------------------------------- packing
    def _units(self, blocks: list[Block]) -> list[list[Block]]:
        """Group blocks that must stay together: intro sentence + equation(s) + 'where ...'."""
        units: list[list[Block]] = []
        for b in blocks:
            if units:
                prev = units[-1][-1]
                attach = False
                if b.kind == "equation" and prev.kind in ("paragraph", "equation", "list_item"):
                    attach = True
                elif prev.kind == "equation" and b.kind == "paragraph" and re.match(r"^(where|in which|with|and|so|that is|here|for)\b", b.text, re.I):
                    attach = True
                elif prev.kind == "paragraph" and prev.text.rstrip().endswith(":") and b.kind in ("list_item", "equation"):
                    attach = True
                elif prev.kind == "list_item" and b.kind == "list_item":
                    attach = True
                if attach and self.count("\n".join(self.render_block(x) for x in units[-1] + [b])) <= self.max_tokens:
                    units[-1].append(b)
                    continue
            units.append([b])
        return units

    def _split_long(self, b: Block) -> list[str]:
        text = self.render_block(b)
        if self.count(text) <= self.max_tokens:
            return [text]
        pieces = SENT_SPLIT.split(text) if b.kind not in ("algorithm", "figure", "table") else text.split("\n")
        out, cur = [], ""
        joiner = " " if b.kind not in ("algorithm", "figure", "table") else "\n"
        for p in pieces:
            cand = (cur + joiner + p) if cur else p
            if cur and self.count(cand) > self.target:
                out.append(cur)
                cur = p
            else:
                cur = cand
        if cur:
            out.append(cur)
        return out

    def build(self) -> list[Chunk]:
        by_section: dict[str, list[Block]] = defaultdict(list)
        for b in self.blocks:
            by_section[b.section_id].append(b)
        chunks: list[Chunk] = []
        for sid in self.order:
            sec = self.sections[sid]
            if sec.kind in ("front", "back"):
                continue
            if sec.level <= 2 and (sec.children or sec.epigraph):
                chunks.append(self._section_card(sec))
            blocks = by_section.get(sid, [])
            if not blocks:
                continue
            drafts: list[tuple[str, list[Block]]] = []  # (kind, blocks) or exploded text pieces
            flow: list[Block] = []

            def flush_flow():
                if flow:
                    drafts.extend(("text", u) for u in self._pack(list(flow)))
                    flow.clear()

            for b in blocks:
                if b.kind == "exercise":
                    flush_flow()
                    drafts.append(("exercise", [b]))
                elif b.kind in ("algorithm", "figure", "table"):
                    flush_flow()
                    drafts.append(("figure", [b]))
                else:
                    flow.append(b)
            flush_flow()
            # explode drafts into final texts (very long single blocks get split)
            finals: list[tuple[str, list[Block], str]] = []
            for kind, bl in drafts:
                if len(bl) == 1:
                    for piece in self._split_long(bl[0]):
                        finals.append((kind, bl, piece))
                else:
                    finals.append((kind, bl, "\n\n".join(self.render_block(x) for x in bl)))
            n = len(finals)
            for k, (kind, bl, text) in enumerate(finals, start=1):
                chunks.append(self._make(sec, kind, bl, text, k, n))
        assign_ids(chunks, self.book.book_id)
        return chunks

    def _pack(self, blocks: list[Block]) -> list[list[Block]]:
        packs: list[list[Block]] = []
        cur: list[Block] = []
        cur_tokens = 0
        for unit in self._units(blocks):
            t = self.count("\n\n".join(self.render_block(x) for x in unit))
            if cur and cur_tokens + t > self.target and (cur_tokens + t > self.max_tokens or cur_tokens >= 0.6 * self.target):
                packs.append(cur)
                cur, cur_tokens = [], 0
            cur.extend(unit)
            cur_tokens += t
        if cur:
            # merge a tiny tail into the previous pack when it still fits
            if packs and cur_tokens < 0.25 * self.target and self.count(
                    "\n\n".join(self.render_block(x) for x in packs[-1] + cur)) <= self.max_tokens:
                packs[-1].extend(cur)
            else:
                packs.append(cur)
        return packs

    def _make(self, sec: Section, kind: str, blocks: list[Block], text: str, ordinal: int, siblings: int) -> Chunk:
        pages = sorted({(p.pdf, p.label) for b in blocks for p in b.pages})
        page_refs = [PageRef(pdf=p, label=l) for p, l in pages]
        eq_ids = [b.ref_id for b in blocks if b.kind == "equation" and b.ref_id]
        fig_ids = [b.ref_id for b in blocks if b.kind in ("algorithm", "figure", "table") and b.ref_id]
        for m in FIG_REF_RE.finditer(text):
            fid = self.fig_by_num.get(m.group(2))
            if fid and fid not in fig_ids:
                fig_ids.append(fid)
        for m in EQ_REF_RE.finditer(text):
            eid = self.eq_by_num.get(m.group(1))
            if eid and eid not in eq_ids:
                eq_ids.append(eid)
        terms = list(dict.fromkeys(t for b in blocks for t in b.key_terms))
        ckind = {"text": "text", "exercise": "exercise", "figure": "figure"}[kind]
        if ckind == "text" and blocks and all(b.kind == "equation" for b in blocks):
            ckind = "equation"
        return Chunk(
            chunk_id="", book_id=self.book.book_id, section_id=sec.section_id, chapter_number=sec.chapter_number,
            ordinal=ordinal, siblings=siblings, kind=ckind, section_kind=sec.kind,
            header=self.header(sec, page_refs, ordinal, siblings, ckind), text=text, pages=page_refs,
            block_ids=[b.block_id for b in blocks], equation_ids=eq_ids, figure_ids=fig_ids, key_terms=terms,
            n_tokens=self.count(text),
        )

    def _section_card(self, sec: Section) -> Chunk:
        lines = []
        word = "Appendix" if sec.kind == "appendix" and sec.level == 1 else ("Chapter" if sec.level == 1 else "Section")
        lines.append(f"{word} {sec.number} {sec.title}".strip())
        if sec.epigraph:
            lines.append(sec.epigraph)
        subs = []
        for cid in sec.children:
            c = self.sections[cid]
            subs.append(f"{c.number} {c.title}".strip())
        if subs:
            lines.append("Contents: " + "; ".join(subs))
        # key terms and numbered equations defined anywhere under this section
        under = {sec.section_id}
        stack = list(sec.children)
        while stack:
            s = stack.pop()
            under.add(s)
            stack.extend(self.sections[s].children)
        terms = list(dict.fromkeys(t for b in self.blocks if b.section_id in under for t in b.key_terms))
        if terms:
            lines.append("Key terms: " + ", ".join(terms[:60]))
        eqs = [e for e in self.eqs.values() if e.section_id in under and e.number]
        if eqs:
            lines.append("Numbered equations: " + ", ".join(f"({e.number})" for e in eqs[:40]))
        text = "\n".join(lines)
        page_refs = [p for p in (sec.start, sec.end) if p]
        return Chunk(
            chunk_id="", book_id=self.book.book_id, section_id=sec.section_id, chapter_number=sec.chapter_number,
            ordinal=0, siblings=0, kind="section_card", section_kind=sec.kind,
            header=self.header(sec, page_refs, 0, 0, "section_card"), text=text, pages=page_refs,
            equation_ids=[e.eq_id for e in eqs[:40]], key_terms=terms[:60], n_tokens=self.count(text),
        )


def assign_ids(chunks: list[Chunk], book_id: str) -> None:
    """Sequential ids; prev/next link consecutive content chunks of the same section."""
    for i, c in enumerate(chunks):
        c.chunk_id = f"{book_id}:c{i:05d}"
    for i, c in enumerate(chunks):
        if c.kind == "section_card":
            continue
        prev = chunks[i - 1] if i > 0 else None
        nxt = chunks[i + 1] if i + 1 < len(chunks) else None
        c.prev_id = prev.chunk_id if prev and prev.section_id == c.section_id and prev.kind != "section_card" else None
        c.next_id = nxt.chunk_id if nxt and nxt.section_id == c.section_id and nxt.kind != "section_card" else None
