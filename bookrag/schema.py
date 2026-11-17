"""Typed records produced by ingestion and consumed by indexing, retrieval and the API.

Every record carries enough provenance to be cited on its own: book, edition, chapter,
section path, printed page label and PDF page index.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SectionKind = Literal["front", "core", "summary", "notes", "exercises", "appendix", "back"]
BlockKind = Literal[
    "paragraph", "equation", "algorithm", "figure", "table", "list_item", "exercise", "epigraph", "heading", "footnote"
]


class BookMeta(BaseModel):
    book_id: str
    title: str
    subtitle: str = ""
    authors: list[str] = Field(default_factory=list)
    edition: str = ""
    year: int | None = None
    publisher: str = ""
    isbn: str = ""
    source_file: str
    source_sha256: str
    pdf_page_count: int
    # pdf_page_index (0-based) -> printed label ("652", "xiii")
    page_labels: dict[int, str] = Field(default_factory=dict)
    ingest_version: str = ""


class PageRef(BaseModel):
    pdf: int = Field(description="0-based PDF page index")
    label: str = Field(description="Page number as printed in the book")


class Section(BaseModel):
    section_id: str  # "{book_id}:17.2.1" or "{book_id}:17.s:exercises"
    book_id: str
    number: str  # "17.2.1", "17", "A", "" for unnumbered
    title: str
    level: int  # 0=part, 1=chapter, 2=section, 3=subsection, 4=subsubsection
    kind: SectionKind = "core"
    parent_id: str | None = None
    part: str = ""  # "IV Uncertain knowledge and reasoning"
    chapter_number: str = ""
    chapter_title: str = ""
    path: list[str] = Field(default_factory=list)  # ["17 Making Complex Decisions", "17.2 Value Iteration", ...]
    start: PageRef | None = None
    end: PageRef | None = None
    epigraph: str = ""  # chapter "In which we ..." blurb, when the book has one
    children: list[str] = Field(default_factory=list)


class Block(BaseModel):
    """Atomic content unit in reading order. Chunks are made of whole blocks."""

    block_id: str
    book_id: str
    section_id: str
    kind: BlockKind
    text: str  # exact text with inline math rebuilt as x^{2}, U_{i}(s)
    pages: list[PageRef]
    bbox: list[float] | None = None  # on first page, PDF points
    ref_id: str | None = None  # equation/figure id when kind is equation/algorithm/figure/table
    key_terms: list[str] = Field(default_factory=list)  # margin terms printed beside this block


class Equation(BaseModel):
    eq_id: str  # "{book_id}:eq:17.5" or "{book_id}:eq:p652.2"
    book_id: str
    number: str  # "17.5", "" when unnumbered
    latex: str  # best LaTeX available
    latex_source: Literal["ocr", "layout", "manual"] = "layout"
    text_layer: str  # glyphs exactly as stored in the PDF (unknown glyphs as ⟨?⟩)
    variables: list[str] = Field(default_factory=list)
    verified: bool = False  # OCR LaTeX agrees with the PDF text layer
    verification_score: float = 0.0
    section_id: str
    page: PageRef
    bbox: list[float]
    image: str = ""  # path relative to the book dir
    context_before: str = ""  # sentence that introduces the equation
    context_after: str = ""  # sentence that follows (often "where ... is ...")


class Figure(BaseModel):
    fig_id: str  # "{book_id}:fig:3.11"
    book_id: str
    kind: Literal["figure", "algorithm", "table"]
    number: str
    caption: str
    text: str = ""  # text found inside the figure box (pseudocode, table cells)
    section_id: str
    page: PageRef
    bbox: list[float]
    image: str = ""


class KeyTerm(BaseModel):
    term: str
    book_id: str
    section_id: str
    page: PageRef
    sentence: str = ""  # body sentence printed beside the margin term


class Chunk(BaseModel):
    chunk_id: str  # "{book_id}:c{n:05d}"
    book_id: str
    section_id: str
    chapter_number: str
    ordinal: int  # 1-based position inside its section
    siblings: int  # number of chunks in the section
    kind: Literal["text", "section_card", "exercise", "figure", "equation"] = "text"
    section_kind: SectionKind = "core"
    header: str  # human/embedding label: book > chapter > section path, pages, "part 2 of 4"
    text: str  # exact book text for this chunk
    pages: list[PageRef]
    block_ids: list[str] = Field(default_factory=list)
    equation_ids: list[str] = Field(default_factory=list)
    figure_ids: list[str] = Field(default_factory=list)
    key_terms: list[str] = Field(default_factory=list)
    prev_id: str | None = None
    next_id: str | None = None
    n_tokens: int = 0

    def index_text(self) -> str:
        return f"{self.header}\n{self.text}"
