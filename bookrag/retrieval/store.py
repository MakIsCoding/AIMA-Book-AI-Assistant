"""Loads ingested books (structure, chunks, equations, figures, glossary) into memory."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..config import settings


@dataclass
class Book:
    book_id: str
    dir: Path
    meta: dict
    sections: dict[str, dict]
    section_order: list[str]
    chunks: list[dict]
    equations: dict[str, dict]
    figures: dict[str, dict]
    terms: list[dict]
    chunk_by_id: dict[str, dict] = field(default_factory=dict)
    chunks_by_section: dict[str, list[dict]] = field(default_factory=dict)

    @property
    def short_title(self) -> str:
        ed = self.meta.get("edition")
        return f"{self.meta['title']}" + (f" ({ed} ed.)" if ed else "")

    def citation(self) -> dict:
        m = self.meta
        return {k: m.get(k) for k in ("book_id", "title", "subtitle", "authors", "edition", "year", "publisher", "isbn")}

    def reading_units(self) -> list[str]:
        """Linear reading order: each chapter's introduction, then each of its top-level sections."""
        units = []
        for sid in self.section_order:
            s = self.sections[sid]
            if s["level"] == 1 and s["kind"] in ("core", "appendix"):
                units.append(sid)
                units.extend(c for c in s.get("children", []) if self.sections[c]["kind"] != "notes")
        return units

    def unit_for(self, sid: str) -> str:
        """The reading page that contains a section (subsections are read inside their parent)."""
        s = self.sections[sid]
        while s["level"] > 2 and s.get("parent_id"):
            s = self.sections[s["parent_id"]]
        return s["section_id"]

    def descendants(self, sid: str) -> list[str]:
        out = []
        for c in self.sections[sid].get("children", []):
            out.append(c)
            out.extend(self.descendants(c))
        return out

    def toc(self) -> list[dict]:
        """Nested table of contents for the explorer."""
        def node(sid: str) -> dict:
            s = self.sections[sid]
            return {
                "id": sid, "number": s["number"], "title": s["title"], "level": s["level"], "kind": s["kind"],
                "part": s.get("part", ""), "start": s.get("start"), "end": s.get("end"),
                "epigraph": s.get("epigraph", ""), "n_chunks": len(self.chunks_by_section.get(sid, [])),
                "children": [node(c) for c in s.get("children", [])],
            }
        return [node(sid) for sid in self.section_order if self.sections[sid]["level"] == 1]


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_book(book_dir: Path) -> Book:
    meta = _read_json(book_dir / "book.json")
    sections = _read_json(book_dir / "sections.json")
    with open(book_dir / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    book = Book(
        book_id=meta["book_id"], dir=book_dir, meta=meta,
        sections={s["section_id"]: s for s in sections}, section_order=[s["section_id"] for s in sections],
        chunks=chunks,
        equations={e["eq_id"]: e for e in _read_json(book_dir / "equations.json")},
        figures={f["fig_id"]: f for f in _read_json(book_dir / "figures.json")},
        terms=_read_json(book_dir / "terms.json"),
    )
    book.chunk_by_id = {c["chunk_id"]: c for c in chunks}
    for c in chunks:
        book.chunks_by_section.setdefault(c["section_id"], []).append(c)
    return book


class Library:
    def __init__(self, data_dir: Path | None = None, only: list[str] | None = None):
        data_dir = data_dir or settings.data_dir
        only = only or settings.books
        self.books: dict[str, Book] = {}
        for d in sorted(Path(data_dir).glob("*/book.json")):
            if only and d.parent.name not in only:
                continue
            if not (d.parent / "index" / "meta.json").exists():
                continue
            b = load_book(d.parent)
            self.books[b.book_id] = b
        if not self.books:
            raise RuntimeError(f"No indexed books found in {data_dir}. Run ingestion and indexing first.")

    def chunk(self, chunk_id: str) -> dict | None:
        book = self.books.get(chunk_id.split(":", 1)[0])
        return book.chunk_by_id.get(chunk_id) if book else None

    def book_of(self, any_id: str) -> Book | None:
        return self.books.get(any_id.split(":", 1)[0])

    def section(self, section_id: str) -> dict | None:
        b = self.book_of(section_id)
        return b.sections.get(section_id) if b else None

    def equation(self, eq_id: str) -> dict | None:
        b = self.book_of(eq_id)
        return b.equations.get(eq_id) if b else None

    def figure(self, fig_id: str) -> dict | None:
        b = self.book_of(fig_id)
        return b.figures.get(fig_id) if b else None
