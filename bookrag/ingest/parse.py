"""Turn a born-digital book PDF into sections, blocks, equations, figures and key terms.

The parser works from typographic evidence learned per book (see pdf.learn_style):
  * chapter openers: a very large chapter number or a large title at the top of a page
  * numbered headings: "17.2.1 Title" set larger or bolder than body text
  * unnumbered headings: short all-caps / bold lines (SUMMARY, EXERCISES, ...)
  * running headers/footers: rows at a fixed y position on many pages (carry page labels)
  * margin notes: small text left of the column (AIMA's key terms)
  * captions: "Figure 3.11 ..." / "Table 2.1 ..." and the box of content above them
  * display equations: indented rows set mostly in math fonts, with "(17.5)" tags
The printed Contents pages (or the PDF outline when present) supply canonical titles
and the Part grouping, and are used to cross-check what the body headings say.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import pymupdf

from ..schema import Block, Equation, Figure, KeyTerm, PageRef, Section
from .pdf import UNKNOWN_GLYPH, BookStyle, Row, build_rows, page_spans

NUM_HEADING_RE = re.compile(r"^((?:\d+|[A-Z])(?:\.\d+)+)\s+(\S.*)$")
CAPTION_RE = re.compile(r"^(Figure|Fig\.|Table|Algorithm|Listing)\s+((?:\d+|[A-Z])(?:\.\d+)*)[.:]?\s*(.*)$")
TAG_RE = re.compile(r"^\((\d+(?:\.\d+)*[a-z]?)\)$")
EXERCISE_RE = re.compile(r"^((?:\d+|[A-Z])\.\d+)\s+(.*)$")
ROMAN_RE = re.compile(r"^[ivxlcdm]+$", re.IGNORECASE)
BRACKET_ONLY_RE = re.compile(r"^[\s⎧⎨⎩⎪⎫⎬⎭⎛⎜⎝⎞⎟⎠⎡⎢⎣⎤⎥⎦]+$")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"“])")
LEADER_RE = re.compile(r"(?:\s*\.\s*){3,}")
SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "vs", "with", "over"}
KIND_KEYWORDS = [
    ("exercises", re.compile(r"\bexercises?\b|\bproblems\b", re.I)),
    ("notes", re.compile(r"bibliograph|historical notes|further reading|references", re.I)),
    ("summary", re.compile(r"^summary\b|chapter summary|key points", re.I)),
]
BACK_TITLES = re.compile(r"^(bibliography|references|index|glossary|author index|subject index)$", re.I)
FRONT_TITLES = re.compile(r"^(preface|contents|table of contents|about the authors?|acknowledg|foreword|dedication|copyright|list of)", re.I)


def roman_to_int(s: str) -> int:
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    total, prev = 0, 0
    for ch in reversed(s.lower()):
        v = vals[ch]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total


def smart_title(text: str) -> str:
    """Title-case ALL-CAPS headings; leave mixed-case text untouched."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isupper() for c in letters) / len(letters) < 0.85:
        return text
    acronyms = {"AI", "MDP", "MDPS", "CSP", "CSPS", "HMM", "HMMS", "SAT", "DBN", "RBF", "SVM", "NLP", "POMDP", "POMDPS", "EM", "PAC", "3D", "2D"}
    words = text.lower().split()
    out = []
    after_colon = False
    for i, w in enumerate(words):
        core = w.strip(":;,.()'\"’")
        if core.upper() in acronyms:
            out.append(w.replace(core, core.upper().replace("MDPS", "MDPs").replace("CSPS", "CSPs").replace("HMMS", "HMMs").replace("POMDPS", "POMDPs")))
        elif i and w in SMALL_WORDS and not after_colon:
            out.append(w)
        else:
            out.append(w[:1].upper() + w[1:])
        after_colon = w.endswith(":")
    return " ".join(out)


def norm_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "x"


@dataclass
class TocEntry:
    kind: str  # part | chapter | section | other
    number: str
    title: str
    page_label: str = ""
    part: str = ""


@dataclass
class ParseResult:
    sections: list[Section]
    blocks: list[Block]
    equations: list[Equation]
    figures: list[Figure]
    terms: list[KeyTerm]
    page_labels: dict[int, str]
    toc: list[TocEntry]
    report: dict = field(default_factory=dict)


class BookParser:
    def __init__(self, doc: pymupdf.Document, style: BookStyle, book_id: str, skip_pages: set[int] | None = None):
        self.doc = doc
        self.style = style
        self.book_id = book_id
        self.skip_pages = skip_pages or set()
        self.rows: dict[int, list[Row]] = {}
        self.page_labels: dict[int, str] = {}

    # ------------------------------------------------------------------ pass 1
    def load_rows(self) -> None:
        for p in range(self.doc.page_count):
            if p in self.skip_pages:
                self.rows[p] = []
                continue
            self.rows[p] = build_rows(p, page_spans(self.doc[p], self.style.body_family), self.style)

    def detect_running_heads(self) -> None:
        """Rows that sit at the same y position near the page edge on many pages."""
        h = self.style.page_height
        band_counts: Counter = Counter()
        for p, rows in self.rows.items():
            seen = set()
            for r in rows:
                if r.y1 < 0.11 * h or r.y0 > 0.89 * h:
                    key = round(r.y0 / 2)
                    if key not in seen:
                        band_counts[key] += 1
                        seen.add(key)
        n = max(1, len(self.rows))
        bands = {k for k, c in band_counts.items() if c > 0.15 * n}
        for p, rows in self.rows.items():
            if not rows:
                continue
            for r in rows:
                in_top, in_bottom = r.y1 < 0.11 * h, r.y0 > 0.89 * h
                if not (in_top or in_bottom):
                    continue
                bare_number = bool(re.fullmatch(r"\d+|[ivxlcdm]+", r.plain, re.I))
                # A running head/foot is at the very edge: nothing above a header, nothing below a footer.
                # (A body line that merely shares a frequent y position, e.g. where footnotes usually
                # sit, is not one.) A bare page number in the band always is.
                at_edge = (all(q.y0 >= r.y0 - 1 for q in rows if q is not r and q.zone == "body") if in_top
                           else all(q.y1 <= r.y1 + 1 for q in rows if q is not r and q.zone == "body"))
                # small print at the edge (the last line of a footnote) is content unless it carries a page number
                tokens = r.plain.split()
                has_page_no = bool(tokens) and any(t.isdigit() or ROMAN_RE.match(t) for t in (tokens[0], tokens[-1]))
                small_print = r.size < 0.92 * self.style.body_size
                if bare_number or (round(r.y0 / 2) in bands and at_edge and (has_page_no or not small_print)):
                    r.role = "header" if in_top else "footer"
                    for token in (r.plain.split()[:1] + r.plain.split()[-1:]):
                        if token.isdigit() or ROMAN_RE.match(token):
                            self.page_labels.setdefault(p, token)
        self._fill_page_labels()

    def _fill_page_labels(self) -> None:
        """Interpolate labels for pages without a running head (chapter openers, figures)."""
        n = self.doc.page_count
        numeric = {p: int(v) for p, v in self.page_labels.items() if v.isdigit()}
        roman = {p: roman_to_int(v) for p, v in self.page_labels.items() if ROMAN_RE.match(v)}
        # discard outliers whose offset disagrees with both neighbours
        offsets = {p: p - v for p, v in numeric.items()}
        good = {}
        keys = sorted(offsets)
        for i, p in enumerate(keys):
            nb = [offsets[keys[j]] for j in (i - 1, i + 1) if 0 <= j < len(keys)]
            if not nb or offsets[p] in nb:
                good[p] = numeric[p]
        labels = {}
        last_p, last_v = None, None
        for p in range(n):
            if p in good:
                last_p, last_v = p, good[p]
                labels[p] = str(good[p])
            elif last_p is not None:
                nxt = next((q for q in sorted(good) if q > p), None)
                if nxt is None or good[nxt] - last_v == nxt - last_p:
                    labels[p] = str(last_v + (p - last_p))
        first_arabic = min(good) if good else n
        if good:  # extend the first arabic run backwards (chapter 1 opener has no running head)
            off = first_arabic - good[first_arabic]
            while first_arabic - 1 >= 0 and (first_arabic - 1) - off >= 1 and (first_arabic - 1) not in roman:
                first_arabic -= 1
                labels[first_arabic] = str(first_arabic - off)
        for p in range(first_arabic):
            if p in roman:
                labels[p] = self.page_labels[p]
        rp = {p: v for p, v in roman.items() if p < first_arabic}
        if rp:
            off = Counter(p - v for p, v in rp.items()).most_common(1)[0][0]
            for p in range(first_arabic):
                if p not in labels and p - off >= 1:
                    labels[p] = _int_to_roman(p - off)
        for p in range(n):
            labels.setdefault(p, f"pdf{p + 1}")
        self.page_labels = labels

    def label(self, p: int) -> PageRef:
        return PageRef(pdf=p, label=self.page_labels.get(p, f"pdf{p + 1}"))

    # ------------------------------------------------------------ contents
    def parse_contents(self) -> list[TocEntry]:
        outline = self.doc.get_toc(simple=True)
        if outline:
            return self._toc_from_outline(outline)
        entries: list[TocEntry] = []
        big = 1.6 * self.style.body_size
        limit = max(30, self.doc.page_count // 15)
        in_contents = False
        part = ""
        for p in range(min(limit, self.doc.page_count)):
            rows = [r for r in self.rows[p] if r.role not in ("header", "footer")]
            if not rows:
                continue
            titles = [r for r in rows if r.size >= big]
            if titles and norm_title(titles[0].plain) in ("contents", "table of contents", "brief contents"):
                in_contents = True
                entries = [] if norm_title(titles[0].plain) == "contents" else entries
            elif titles and in_contents:
                break
            if not in_contents:
                continue
            # contents lines put the page number far to the right: merge rows sharing a baseline
            merged: list[Row] = []
            for r in sorted(rows, key=lambda r: (round(r.y0), r.x0)):
                if merged and abs(merged[-1].y0 - r.y0) < 2 and merged[-1].zone == r.zone:
                    merged[-1] = Row(page=r.page, spans=merged[-1].spans + r.spans, zone=r.zone,
                                     text=merged[-1].text + " " + r.text)
                else:
                    merged.append(r)
            for r in merged:
                text = LEADER_RE.sub(" ", r.text).strip()
                m_page = re.match(r"^(.*?)\s+(\d+|[ivxlcdm]+)$", text)
                body, page_label = (m_page.group(1), m_page.group(2)) if m_page else (text, "")
                if not page_label and r.all_bold:
                    m = re.match(r"^([IVXLC]+)\s+(.+)$", body)
                    if m:
                        part = f"{m.group(1)} {m.group(2)}"
                        entries.append(TocEntry("part", m.group(1), m.group(2), "", part))
                    continue
                m = re.match(r"^((?:\d+|[A-Z])(?:\.\d+)+)\s+(.+)$", body)
                if m and page_label:
                    entries.append(TocEntry("section", m.group(1), m.group(2).strip(), page_label, part))
                    continue
                m = re.match(r"^(\d+|[A-Z])\s+(.+)$", body)
                if m and page_label and r.first_bold:
                    entries.append(TocEntry("chapter", m.group(1), m.group(2).strip(), page_label, part))
                    continue
                if page_label and r.first_bold and len(body) < 60:
                    entries.append(TocEntry("other", "", body, page_label, part))
        return entries

    def _toc_from_outline(self, outline: list) -> list[TocEntry]:
        entries = []
        part = ""
        for level, title, _page in outline:
            title = title.strip()
            m = re.match(r"^(?:part\s+)?([IVXLC]+)[.:]?\s+(.+)$", title, re.I)
            if m and re.match(r"^part\b", title, re.I):
                part = f"{m.group(1)} {m.group(2)}"
                entries.append(TocEntry("part", m.group(1), m.group(2), "", part))
                continue
            m = re.match(r"^(?:chapter\s+)?((?:\d+|[A-Z])(?:\.\d+)*)[.:]?\s+(.+)$", title, re.I)
            if m:
                kind = "section" if "." in m.group(1) else "chapter"
                entries.append(TocEntry(kind, m.group(1), m.group(2), "", part))
            else:
                entries.append(TocEntry("other", "", title, "", part))
        return entries

    # ------------------------------------------------------------ pass 2
    def parse(self) -> ParseResult:
        self.load_rows()
        self.detect_running_heads()
        toc = self.parse_contents()
        toc_by_num = {e.number: e for e in toc if e.kind in ("chapter", "section")}
        toc_other = {norm_title(e.title): e for e in toc if e.kind in ("other", "chapter")}
        self._vocab = self._build_vocab()

        st = self.style
        bs = st.body_size
        sections: dict[str, Section] = {}
        order: list[str] = []
        blocks: list[Block] = []
        equations: list[Equation] = []
        figures: list[Figure] = []
        terms: list[KeyTerm] = []
        stats = Counter()

        root_id = f"{self.book_id}:front"
        sections[root_id] = Section(section_id=root_id, book_id=self.book_id, number="", title="Front matter",
                                    level=1, kind="front", path=["Front matter"], start=self.label(0))
        order.append(root_id)
        stack: list[str] = [root_id]  # current section path, chapter at index 0
        chapter: Section = sections[root_id]
        last_heading_num: tuple = ()
        seen_chapters = 0
        in_back = False

        para: list[Row] = []
        para_kind = "paragraph"
        para_ref: str | None = None

        def current() -> Section:
            return sections[stack[-1]]

        pending_figs: list[Figure] = []
        pending_notes: list[str] = []
        note_page = [0]  # footnote texts waiting for the interrupted paragraph to end
        note_rows: list[Row] = []

        def emit_notes(force: bool = False) -> None:
            # wait until the text before has finished its sentence (a footnote must not split one)
            if not force and blocks and not re.search(r"[.!?:]['\"”’)\]]*\s*$", blocks[-1].text):
                return
            while pending_notes:
                raw = pending_notes.pop(0)
                m = re.match(r"\^\{?(\d+)\}?\s*(.*)", raw, re.S)
                num, body = (m.group(1), m.group(2)) if m else ("", raw)
                blocks.append(Block(block_id=f"{self.book_id}:b{len(blocks):06d}", book_id=self.book_id,
                                    section_id=current().section_id, kind="footnote",
                                    text=f"Footnote {num}: {body.strip()}" if num else body.strip(),
                                    pages=[self.label(note_page[0])], ref_id=f"Footnote {num}" if num else None))

        def emit_figure(fig: Figure) -> None:
            label = "Table" if fig.kind == "table" else "Figure"
            body = f"[{label} {fig.number}] {fig.caption}"
            if fig.text:
                body += "\n" + fig.text
            blocks.append(Block(block_id=f"{self.book_id}:b{len(blocks):06d}", book_id=self.book_id,
                                section_id=fig.section_id, kind="algorithm" if fig.kind == "algorithm" else fig.kind,
                                text=body, pages=[fig.page], bbox=fig.bbox, ref_id=fig.fig_id))

        def flush_para():
            nonlocal para, para_kind, para_ref
            if not para:
                while pending_figs:
                    emit_figure(pending_figs.pop(0))
                emit_notes()
                return
            text = self._join_rows(para)
            if text.strip():
                key_terms = [t for r in para for t in r.meta.get("terms", [])]
                pages = sorted({r.page for r in para})
                blk = Block(
                    block_id=f"{self.book_id}:b{len(blocks):06d}",
                    book_id=self.book_id,
                    section_id=current().section_id,
                    kind=para_kind,
                    text=text,
                    pages=[self.label(p) for p in pages],
                    bbox=para[0].bbox,
                    ref_id=para_ref,
                    key_terms=list(dict.fromkeys(key_terms)),
                )
                blocks.append(blk)
                for t in (blk.key_terms if current().kind not in ("front", "back") else []):
                    terms.append(KeyTerm(term=t, book_id=self.book_id, section_id=blk.section_id,
                                         page=self.label(para[0].page), sentence=_sentence_with(text, t)))
            para = []
            para_kind = "paragraph"
            para_ref = None
            while pending_figs:
                emit_figure(pending_figs.pop(0))
            emit_notes()

        def open_section(number: str, title: str, level: int, kind: str, page: int, epigraph: str = ""):
            nonlocal chapter
            flush_para()
            emit_notes(force=True)
            while len(stack) > 1 and sections[stack[-1]].level >= level:
                stack.pop()
            if level == 1:
                stack.clear()
            parent = sections[stack[-1]] if stack else None
            if number:
                sid = f"{self.book_id}:{number}"
            else:
                base = chapter.number if (parent and level > 1) else "x"
                sid = f"{self.book_id}:{base}.{slug(title)}"
            while sid in sections:
                sid += "~"
            chap = chapter if level > 1 else None
            path = (parent.path if parent and level > 1 else []) + [f"{number} {title}".strip()]
            sec = Section(
                section_id=sid, book_id=self.book_id, number=number, title=title, level=level, kind=kind,
                parent_id=parent.section_id if parent and level > 1 else None,
                part="", chapter_number=(chap.number if chap else number), chapter_title=(chap.title if chap else title),
                path=path, start=self.label(page), epigraph=epigraph,
            )
            if chap is not None and chap.kind in ("appendix", "front", "back") and kind == "core":
                sec.kind = chap.kind
            sections[sid] = sec
            order.append(sid)
            if parent and level > 1:
                parent.children.append(sid)
            stack.append(sid)
            if level == 1:
                chapter = sec
            return sec

        for p in range(self.doc.page_count):
            rows = [r for r in self.rows[p] if r.role not in ("header", "footer")]
            if not rows:
                continue
            # A chapter can open part-way down a page that started in front matter, so decide from
            # the page itself: pages carrying a chapter opener have real margin notes.
            opens_chapter = any(r.size >= 2.4 * bs and re.fullmatch(r"\d+|[A-Z]", r.plain) for r in rows)
            if chapter.kind in ("front", "back") and not opens_chapter:
                for r in rows:
                    if r.zone == "margin":
                        r.zone = "body"  # two-column index/bibliography text, not margin notes
            else:
                self._mark_margin_terms(rows)
            self._mark_figures(p, rows, figures, current, stats)
            self._mark_equations(p, rows, equations, current, stats)

            i = 0
            while i < len(rows):
                r = rows[i]
                if r.role in ("figure", "caption", "margin", "equation_part"):
                    i += 1
                    continue
                if r.role == "equation":
                    flush_para()
                    eq = r.meta["equation"]
                    eq.section_id = current().section_id
                    blocks.append(Block(block_id=f"{self.book_id}:b{len(blocks):06d}", book_id=self.book_id,
                                        section_id=eq.section_id, kind="equation",
                                        text=f"[Equation {eq.number}] {eq.text_layer}" if eq.number else f"[Equation] {eq.text_layer}",
                                        pages=[eq.page], bbox=eq.bbox, ref_id=eq.eq_id))
                    i += 1
                    continue
                if r.role == "figure_anchor":
                    fig = r.meta["figure"]
                    fig.section_id = current().section_id
                    if para and not re.search(r"[.!?:]\W*$", para[-1].text):
                        # a paragraph running across this figure (often over a page break):
                        # place the figure after the paragraph, as a reader would read it
                        pending_figs.append(fig)
                    else:
                        flush_para()
                        emit_figure(fig)
                    i += 1
                    continue

                # ---- chapter opener (big number)
                if r.size >= 2.4 * bs and re.fullmatch(r"\d+|[A-Z]", r.plain) and r.y0 < 0.45 * st.page_height:
                    num = r.plain
                    title_rows = []
                    j = i + 1
                    while j < len(rows) and rows[j].size >= 1.5 * bs:
                        title_rows.append(rows[j])
                        j += 1
                    raw_title = " ".join(t.plain for t in title_rows)
                    toc_e = toc_by_num.get(num)
                    title = toc_e.title if toc_e else smart_title(raw_title)
                    epi, j = self._epigraph(rows, j)
                    seen_chapters += 1
                    kind = "appendix" if (not num.isdigit()) else "core"
                    sec = open_section(num, title, 1, kind, p, epi)
                    sec.part = self._part_label(toc, num) if kind == "core" else "Appendices"
                    last_heading_num = (num,)
                    stats["chapters"] += 1
                    i = j
                    continue

                # ---- unnumbered big title (Preface, Bibliography, appendix titles)
                if r.size >= 1.6 * bs and r.y0 < 0.35 * st.page_height and not NUM_HEADING_RE.match(r.plain):
                    title_rows = [r]
                    j = i + 1
                    while j < len(rows) and rows[j].size >= 1.6 * bs:
                        title_rows.append(rows[j])
                        j += 1
                    raw = " ".join(t.plain for t in title_rows)
                    nt = norm_title(raw)
                    toc_e = toc_other.get(nt)
                    if BACK_TITLES.match(raw.strip()):
                        in_back = True
                        open_section("", smart_title(raw), 1, "back", p)
                    elif FRONT_TITLES.match(raw.strip()) or seen_chapters == 0:
                        open_section("", smart_title(raw), 1, "front", p)
                    else:
                        num = toc_e.number if toc_e and toc_e.number else ""
                        if not num:
                            # appendix printed without its letter: next letter after previous appendix
                            prev_app = [s for s in sections.values() if s.kind == "appendix" and s.level == 1]
                            num = chr(ord("A") + len(prev_app))
                        title = toc_e.title if toc_e else smart_title(raw)
                        epi, j = self._epigraph(rows, j)
                        sec = open_section(num, title, 1, "appendix", p, epi)
                        sec.part = "Appendices"
                        last_heading_num = (num,)
                    stats["top_level_unnumbered"] += 1
                    i = j
                    continue

                # ---- numbered heading
                m = NUM_HEADING_RE.match(r.plain)
                if (m and chapter.number and (r.size >= 1.04 * bs or r.all_bold)
                        and m.group(1).split(".")[0] == chapter.number and len(r.plain) < 140
                        and not (current().kind == "exercises" and r.size < 1.04 * bs)):
                    num = m.group(1)
                    key = tuple(num.split("."))
                    if self._num_after(key, last_heading_num):
                        toc_e = toc_by_num.get(num)
                        title = toc_e.title if toc_e else smart_title(m.group(2).strip())
                        level = len(key)
                        open_section(num, title, level, _kind_for(title), p)
                        last_heading_num = key
                        stats["numbered_headings"] += 1
                        i += 1
                        continue

                # ---- unnumbered section heading (SUMMARY, EXERCISES, ...)
                plain = r.plain
                if (chapter.kind not in ("front", "back") and len(plain) <= 70 and len(plain.split()) <= 8
                        and plain.upper() == plain and any(c.isalpha() for c in plain)
                        and (r.x0 < st.col_x0 - 5 or r.size >= 1.15 * bs or r.all_bold)
                        and r.size >= 0.8 * bs  # small caps margin notes are key terms, not headings
                        and not plain.endswith(".") and r.zone == "body"):
                    title = smart_title(plain)
                    open_section("", title, 2, _kind_for(title), p)
                    stats["unnumbered_headings"] += 1
                    i += 1
                    continue

                # ---- body text
                if r.size < 0.8 * bs and len(r.plain) < 30:
                    i += 1  # stray diagram label outside a detected figure
                    continue
                is_exercise_start = current().kind == "exercises" and r.first_bold and EXERCISE_RE.match(r.plain)
                is_bullet = r.plain[:1] in "•◦▪–" and r.x0 > st.col_x0 + 2
                # ---- footnotes: small text at the foot of the page, starting with a raised number.
                # Collected separately and placed after the paragraph they interrupt.
                small = r.size < 0.92 * bs
                if small and r.y0 > 0.55 * st.page_height and re.match(r"\^\{?\d+\}?\s", r.text):
                    if note_rows:
                        pending_notes.append(self._join_rows(note_rows))
                    note_rows = [r]
                    note_page[0] = r.page
                    i += 1
                    continue
                if note_rows and small and r.page == note_rows[-1].page and r.y0 > note_rows[-1].y0:
                    note_rows.append(r)  # continuation line of the same footnote
                    i += 1
                    continue
                if small and r.y0 > 0.55 * st.page_height and not note_rows and r.zone == "body":
                    # a footnote that runs over to the foot of the next page
                    unfinished = re.compile(r"[.!?]['\"”’)\]]*\s*$")
                    if pending_notes and not unfinished.search(pending_notes[-1]):
                        prev_text = pending_notes[-1]
                        pending_notes[-1] = (prev_text[:-1] if prev_text.endswith("-") else prev_text + " ") + r.text
                        i += 1
                        continue
                    if not pending_notes and blocks and blocks[-1].kind == "footnote" and not unfinished.search(blocks[-1].text):
                        prev_text = blocks[-1].text
                        blocks[-1].text = (prev_text[:-1] if prev_text.endswith("-") else prev_text + " ") + r.text
                        i += 1
                        continue
                if note_rows:
                    pending_notes.append(self._join_rows(note_rows))
                    note_rows = []
                    if not para:
                        flush_para()
                if BRACKET_ONLY_RE.match(r.plain):
                    i += 1  # loose pieces of a tall bracket from a displayed formula
                    continue

                if para:
                    prev = para[-1]
                    new = False
                    ends_sentence = bool(re.search(r"[.!?:]['\"”’)\]]*\s*$", prev.text))
                    short_prev = prev.x1 < st.col_x1 - 2 * bs
                    indented = st.col_x0 + 0.8 * bs < r.x0 < st.col_x0 + 4 * bs
                    same_indent_as_prev = abs(r.x0 - prev.x0) < 2  # inside an indented quotation/block
                    if is_exercise_start or is_bullet:
                        new = True
                    elif prev.page == r.page and r.y0 - prev.y1 > 0.75 * st.line_height:
                        new = True
                    elif (indented and not same_indent_as_prev and para_kind not in ("list_item", "exercise")
                          and (ends_sentence or short_prev)):
                        new = True  # first-line indent of a new paragraph
                    elif abs(r.size - prev.size) > 0.12 * bs:
                        new = True
                    if new:
                        flush_para()
                if not para:
                    if is_exercise_start:
                        para_kind = "exercise"
                        para_ref = f"Exercise {EXERCISE_RE.match(r.plain).group(1)}"
                        stats["exercises"] += 1
                    elif is_bullet:
                        para_kind = "list_item"
                para.append(r)
                i += 1
            # paragraphs may continue across pages; boundaries handled by indent rules
        if note_rows:
            pending_notes.append(self._join_rows(note_rows))
        flush_para()
        emit_notes(force=True)

        # finalize sections: end pages, parts inherited from chapter
        sec_list = [sections[s] for s in order]
        by_id = {s.section_id: s for s in sec_list}
        for s in sec_list:
            if s.level > 1:
                chap = by_id.get(s.path and f"{self.book_id}:{s.chapter_number}") or None
                if chap:
                    s.part = chap.part
                    s.chapter_title = chap.title
        last_block_page: dict[str, int] = {}
        for b in blocks:
            last_block_page[b.section_id] = max(last_block_page.get(b.section_id, 0), b.pages[-1].pdf)
        for idx, s in enumerate(sec_list):
            end = last_block_page.get(s.section_id, s.start.pdf if s.start else 0)
            for child_id in _descendants(s, by_id):
                end = max(end, last_block_page.get(child_id, 0))
            s.end = self.label(end)

        report = dict(stats)
        report.update({
            "sections": len(sec_list),
            "blocks": len(blocks),
            "equations": len(equations),
            "numbered_equations": sum(1 for e in equations if e.number),
            "figures": len(figures),
            "key_terms": len(terms),
            "toc_entries": len(toc),
            "chapters_in_toc": sum(1 for e in toc if e.kind == "chapter"),
        })
        missing = [e.number for e in toc if e.kind in ("chapter", "section") and f"{self.book_id}:{e.number}" not in by_id]
        report["toc_entries_not_found_in_body"] = missing
        return ParseResult(sec_list, blocks, equations, figures, terms, self.page_labels, toc, report)

    # ------------------------------------------------------------ helpers
    def _part_label(self, toc: list[TocEntry], chapter_number: str) -> str:
        for e in toc:
            if e.kind == "chapter" and e.number == chapter_number:
                return e.part
        return ""

    @staticmethod
    def _num_after(key: tuple, last: tuple) -> bool:
        """Heading numbers must increase; rejects stray lines such as '17.2 is shown...'."""
        def conv(t):
            return tuple(int(x) if x.isdigit() else ord(x) for x in t)
        try:
            return conv(key) > conv(last)
        except Exception:
            return True

    def _epigraph(self, rows: list[Row], j: int) -> tuple[str, int]:
        """Italic blurb under a chapter title ('In which we ...')."""
        epi_rows = []
        while j < len(rows):
            r = rows[j]
            italic = all(s.italic for s in r.spans if s.text.strip())
            if italic and r.x0 > self.style.col_x0 + 5 and r.size <= 1.05 * self.style.body_size:
                epi_rows.append(r)
                j += 1
            else:
                break
        return (self._join_rows(epi_rows) if epi_rows else ""), j

    def _mark_margin_terms(self, rows: list[Row]) -> None:
        margin = [r for r in rows if r.zone == "margin"]
        body = [r for r in rows if r.zone == "body"]
        groups: list[list[Row]] = []
        for r in margin:
            r.role = "margin"
            if groups and r.y0 - groups[-1][-1].y1 < 0.6 * r.size:
                groups[-1].append(r)
            else:
                groups.append([r])
        for g in groups:
            raw = " ".join(x.plain for x in g)
            raw = re.sub(r"-\s+", "-", raw).strip()
            if not raw or not any(c.isalpha() for c in raw):
                continue
            yc = (g[0].y0 + g[0].y1) / 2
            target = min(body, key=lambda b: abs((b.y0 + b.y1) / 2 - yc), default=None)
            if target is not None:
                target.meta.setdefault("terms_raw", []).append(raw)

    def _mark_figures(self, p: int, rows: list[Row], figures: list[Figure], current, stats) -> None:
        st = self.style
        bs = st.body_size
        for idx, r in enumerate(rows):
            m = CAPTION_RE.match(r.plain)
            if not m or r.role or not (r.first_bold or r.size < 0.97 * bs):
                continue
            kind_word, number = m.group(1), m.group(2)
            cap_rows = [r]
            j = idx + 1
            while (j < len(rows) and rows[j].role == "" and abs(rows[j].size - r.size) < 0.3
                   and rows[j].y0 - cap_rows[-1].y1 < 0.8 * st.line_height and rows[j].x0 >= r.x0 - 30):
                cap_rows.append(rows[j])
                j += 1
            content: list[Row] = []
            k = idx - 1
            while k >= 0:
                q = rows[k]
                if q.role in ("header", "footer", "caption", "figure", "figure_anchor"):
                    break
                body_text = (st.is_body_like(q) and q.zone == "body" and not q.math_fraction > 0.5
                             and (q.x1 - q.x0) > 0.45 * (st.col_x1 - st.col_x0))
                if body_text or NUM_HEADING_RE.match(q.plain) and q.size >= 1.04 * bs:
                    break
                if q.zone == "margin":
                    k -= 1
                    continue
                content.append(q)
                k -= 1
            content.reverse()
            if not content and kind_word.lower().startswith("tab"):
                k = j
                while k < len(rows) and not st.is_body_like(rows[k]) and rows[k].role == "":
                    content.append(rows[k])
                    k += 1
            for q in content:
                q.role = "figure"
            for q in cap_rows:
                q.role = "caption"
            region = cap_rows + content
            top = min(q.y0 for q in region)
            bottom = max(q.y1 for q in region)
            x0, x1 = st.col_x0, st.col_x1
            graphics = self._page_graphics(p)
            # Boxed figures: the frame's side rules give the true top, and everything inside the box
            # (including labels typeset like body text) belongs to the figure.
            # the previous figure's caption on this page is a hard upper limit for this figure
            barrier = max((q.y1 for q in rows if q.role in ("caption", "figure_anchor") and q.y1 <= cap_rows[0].y0
                           and q not in cap_rows), default=0.0)
            frame = self._frame(graphics, cap_rows, barrier)
            frame_top = frame[0] if frame else None
            if frame:
                # caption lines inside the box (small caps can change the line's font size)
                for q in rows:
                    if q.role == "" and q.zone == "body" and q.y0 >= cap_rows[-1].y1 - 1 and q.y1 <= frame[1] + 2:
                        q.role = "caption"
                        cap_rows.append(q)
                cap_rows.sort(key=lambda q: (round(q.y0), q.x0))
                region = cap_rows + content
                bottom = max(bottom, max(q.y1 for q in cap_rows), min(frame[1], max(q.y1 for q in cap_rows) + 6))
            if frame_top is not None and frame_top < top - 2:
                inside = [q for q in rows if q.role == "" and q not in region and q.zone == "body"
                          and q.y0 >= frame_top - 1 and q.y1 <= cap_rows[0].y0 + 1]
                for q in inside:
                    q.role = "figure"
                content = sorted(content + inside, key=lambda q: (round(q.y0), q.x0))
                region = cap_rows + content
                top = frame_top
            # Text labels rarely reach the top of a drawing: grow up to graphics below the previous text.
            region_ids = {id(q) for q in region}
            ceiling = max((q.y1 for q in rows if q.y1 <= top + 1 and id(q) not in region_ids and q.zone == "body"),
                          default=0.0)
            top = min(top, self._graphics_top(p, ceiling, cap_rows[0].y0, top))
            # Figures can be wider than the text column.
            for a0, b0, a1, b1 in graphics:
                if b0 >= top - 2 and b1 <= bottom + 2:
                    x0, x1 = min(x0, a0), max(x1, a1)
            x0, x1 = max(0.0, x0), min(st.page_width, x1)
            pad_top = max(top - 4, ceiling + 0.5) if ceiling < top else top - 0.5  # never include the line above
            caption = self._join_rows(cap_rows)
            caption = CAPTION_RE.match(caption).group(3) if CAPTION_RE.match(caption) else caption
            text = self._figure_text(content)
            kind = "table" if kind_word.lower().startswith("tab") else ("algorithm" if _looks_like_algorithm(text) else "figure")
            fig = Figure(
                fig_id=f"{self.book_id}:fig:{number}" if kind != "table" else f"{self.book_id}:tab:{number}",
                book_id=self.book_id, kind=kind, number=number, caption=caption.strip(), text=text,
                section_id=current().section_id, page=self.label(p),
                bbox=[round(max(0.0, x0 - 4), 1), round(pad_top, 1), round(min(st.page_width, x1 + 4), 1), round(bottom + 4, 1)],
            )
            if any(f.fig_id == fig.fig_id for f in figures):
                fig.fig_id += f"@{fig.page.label}"
            figures.append(fig)
            r.role = "figure_anchor"
            r.meta["figure"] = fig
            stats[f"{kind}s"] += 1

    def _page_graphics(self, p: int) -> list[tuple[float, float, float, float]]:
        """Vector drawings and raster images on a page (running-head rules excluded)."""
        cache = getattr(self, "_gcache", None)
        if cache is None:
            cache = self._gcache = {}
        if p not in cache:
            page, out = self.doc[p], []
            try:
                out += [(d["rect"].x0, d["rect"].y0, d["rect"].x1, d["rect"].y1) for d in page.get_drawings()]
            except Exception:
                pass
            try:
                out += [tuple(i["bbox"]) for i in page.get_image_info()]
            except Exception:
                pass
            lim = 0.085 * self.style.page_height
            cache[p] = [g for g in out if g[1] > lim and (g[3] - g[1]) < 0.95 * self.style.page_height]
        return cache[p]

    def _frame(self, graphics, cap_rows: list[Row], barrier: float = 0.0) -> tuple[float, float] | None:
        """Top of the box drawn around a figure: vertical rules at the column edges that run
        down through (or to) the caption. Segments drawn in pieces are joined. Boxes of figures
        stacked directly on top of each other touch, so the box may never reach above `barrier`
        (the bottom of the previous figure's caption)."""
        st = self.style
        cap_y0 = cap_rows[0].y0
        verts = sorted((g for g in graphics if (g[2] - g[0]) < 2.5 and (g[3] - g[1]) > 6
                        and (abs(g[0] - st.col_x0) < 12 or abs(g[2] - st.col_x1) < 12)), key=lambda g: (round(g[0]), g[1]))
        merged: list[list[float]] = []
        for g in verts:
            if merged and abs(merged[-1][0] - g[0]) < 1.5 and g[1] <= merged[-1][3] + 4:
                merged[-1][3] = max(merged[-1][3], g[3])
            else:
                merged.append([g[0], g[1], g[2], g[3]])
        hits = [m for m in merged if m[1] < cap_y0 - 2 and m[3] >= cap_y0 - 2]
        if not hits:
            return None
        return max(min(m[1] for m in hits), barrier + 1), max(m[3] for m in hits)

    def _graphics_top(self, p: int, ceiling: float, caption_y0: float, current_top: float) -> float:
        """Topmost graphic (drawing, image or frame rule) between `ceiling` and the caption."""
        page = self.doc[p]
        tops: list[float] = []
        try:
            for d in page.get_drawings():
                r = d.get("rect")
                if r is not None and r.y1 > ceiling + 1 and r.y0 >= ceiling - 1 and r.y0 < caption_y0:
                    tops.append(r.y0)
        except Exception:
            pass
        try:
            for info in page.get_image_info():
                b = info["bbox"]
                if b[3] > ceiling + 1 and b[1] >= ceiling - 1 and b[1] < caption_y0:
                    tops.append(b[1])
        except Exception:
            pass
        # ignore the page's running-head rule and anything implausibly far above the content
        tops = [t for t in tops if t > 0.085 * self.style.page_height and current_top - t < 0.75 * self.style.page_height]
        return min(tops, default=current_top)

    def _figure_text(self, rows: list[Row]) -> str:
        """Keep pseudocode indentation; drop scattered diagram labels."""
        if not rows:
            return ""
        lines = [r for r in rows if len(r.plain) > 2]
        if len(lines) < 2:
            return ""
        left = min(r.x0 for r in lines)
        unit = 0.9 * self.style.body_size
        out = []
        for r in sorted(lines, key=lambda r: (round(r.y0), r.x0)):
            indent = int(round((r.x0 - left) / unit))
            out.append("  " * max(0, min(indent, 12)) + r.text)
        return "\n".join(out)

    def _mark_equations(self, p: int, rows: list[Row], equations: list[Equation], current, stats) -> None:
        st = self.style
        bs = st.body_size
        tags: list[Row] = []
        cand: list[Row] = []
        for r in rows:
            if r.role:
                continue
            if TAG_RE.match(r.plain) and r.x1 > st.col_x1 - 3 * bs:
                tags.append(r)
                continue
            unknown_only = r.plain.replace(UNKNOWN_GLYPH, "").strip() == "" and UNKNOWN_GLYPH in r.text
            mathy = r.math_fraction >= 0.5 or unknown_only
            indented = r.x0 > st.col_x0 + 1.2 * bs
            if mathy and indented and r.zone == "body":
                cand.append(r)
        if not cand and not tags:
            return
        # rows whose tag sits on the same baseline are display equations even when not indented
        for t in tags:
            for r in rows:
                if r is t or r.role or r in cand:
                    continue
                overlap = min(r.y1, t.y1) - max(r.y0, t.y0)
                if overlap > 0.4 * (t.y1 - t.y0) and (r.math_fraction >= 0.3 or r.x0 > st.col_x0 + 1.2 * bs):
                    cand.append(r)
        cand.sort(key=lambda r: (r.y0, r.x0))
        groups: list[list[Row]] = []
        for r in cand:
            if groups and r.y0 - max(q.y1 for q in groups[-1]) < 0.55 * st.line_height:
                groups[-1].append(r)
            else:
                groups.append([r])
        # split groups that carry several tags: each row joins the tag nearest to it
        final: list[tuple[list[Row], Row | None]] = []
        for g in groups:
            gy0, gy1 = min(q.y0 for q in g), max(q.y1 for q in g)
            gtags = [t for t in tags if t.y1 > gy0 - 2 and t.y0 < gy1 + 2]
            if len(gtags) <= 1:
                final.append((g, gtags[0] if gtags else None))
                continue
            buckets: dict[int, list[Row]] = defaultdict(list)
            for q in g:
                yc = (q.y0 + q.y1) / 2
                best = min(range(len(gtags)), key=lambda k: abs((gtags[k].y0 + gtags[k].y1) / 2 - yc))
                buckets[best].append(q)
            for k, t in enumerate(gtags):
                if buckets.get(k):
                    final.append((buckets[k], t))
        for g, tag in final:
            gy0, gy1, gx0 = min(q.y0 for q in g), max(q.y1 for q in g), min(q.x0 for q in g)
            # side labels such as "(Left)" inside the equation's vertical span belong to it
            for r in rows:
                if not r.role and r not in g and r is not tag and r.y0 >= gy0 - 2 and r.y1 <= gy1 + 2 and r.x0 > gx0 and len(r.plain) < 25:
                    g.append(r)
            # untagged groups need a relation or operator; otherwise they are diagram labels
            if tag is None:
                flat = " ".join(q.plain for q in g)
                if not re.search(r"[=≤≥<>←→⇒⇔∧∨≈∝∈∉⊆⊂¬∀∃:≡⊨⊢]", flat) and len(flat.replace(" ", "")) < 12:
                    continue
            number = TAG_RE.match(tag.plain).group(1) if tag else ""
            ordered = sorted(g, key=lambda q: (round(q.y0), q.x0))
            text_layer = " ".join(q.text for q in ordered)
            x0 = min(q.x0 for q in g)
            y0 = min(q.y0 for q in g)
            x1 = max(q.x1 for q in g)
            y1 = max(q.y1 for q in g)
            if tag:
                tag.role = "equation_part"
            eq_id = f"{self.book_id}:eq:{number}" if number else f"{self.book_id}:eq:p{self.label(p).label}.{len(equations)}"
            if any(e.eq_id == eq_id for e in equations[-50:]):
                eq_id += f"@{self.label(p).label}"
            eq = Equation(
                eq_id=eq_id, book_id=self.book_id, number=number, latex=_linear_latex(ordered),
                latex_source="layout", text_layer=text_layer, variables=_variables(text_layer),
                section_id=current().section_id, page=self.label(p),
                bbox=[round(x0 - 3, 1), round(y0 - 3, 1), round(x1 + 3, 1), round(y1 + 3, 1)],
            )
            equations.append(eq)
            anchor = ordered[0]
            for q in ordered:
                q.role = "equation_part"
            anchor.role = "equation"
            anchor.meta["equation"] = eq
            stats["equations_tagged" if number else "equations_untagged"] += 1

    def _build_vocab(self) -> Counter:
        vocab: Counter = Counter()
        for rows in self.rows.values():
            for r in rows:
                for w in re.findall(r"[A-Za-z][A-Za-z\-]+[A-Za-z]", r.plain):
                    vocab[w.lower()] += 1
        return vocab

    def _join_rows(self, rows: list[Row]) -> str:
        out = ""
        for r in rows:
            t = r.text
            for raw in r.meta.get("terms_raw", []):
                r.meta.setdefault("terms", []).append(raw)
            if not out:
                out = t
                continue
            m = re.search(r"([A-Za-z]+)-$", out)
            n = re.match(r"([a-z][A-Za-z]*)", t)
            if m and n:
                left, right = m.group(1), n.group(1)
                joined = (left + right).lower()
                hyph = f"{left}-{right}".lower()
                if self._vocab.get(hyph, 0) > self._vocab.get(joined, 0):
                    out = out + t
                else:
                    out = out[:-1] + t
            else:
                out = out + " " + t
        text = re.sub(r"\s+", " ", out).strip()
        # resolve margin-term casing against the paragraph text
        for r in rows:
            fixed = []
            for raw in r.meta.get("terms", []):
                fixed.append(_term_case(raw, text))
            if fixed:
                r.meta["terms"] = list(dict.fromkeys(fixed))
        return text


def _int_to_roman(n: int) -> str:
    vals = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
            (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def _kind_for(title: str) -> str:
    for kind, rx in KIND_KEYWORDS:
        if rx.search(title):
            return kind
    return "core"


def _descendants(sec: Section, by_id: dict[str, Section]) -> list[str]:
    out = []
    stack = list(sec.children)
    while stack:
        c = stack.pop()
        out.append(c)
        if c in by_id:
            stack.extend(by_id[c].children)
    return out


def _looks_like_algorithm(text: str) -> bool:
    if not text:
        return False
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 3:
        return False
    kw = re.compile(r"^(function|procedure|algorithm|input|output|inputs|returns?|for|for each|if|else|while|loop|repeat|until|do|let|persistent|static|local)\b", re.I)
    hits = sum(1 for l in lines if kw.match(l)) + sum(1 for l in lines if "←" in l or ":=" in l)
    return hits / len(lines) >= 0.3 or lines[0].lower().startswith(("function", "procedure", "algorithm"))


def _variables(text: str) -> list[str]:
    toks = re.findall(r"[A-Za-z](?:_\{[^}]*\}|_[A-Za-z0-9]|\^\{[^}]*\}|′+)?|[α-ωΑ-Ωϵϑϕ]", text)
    seen = []
    for t in toks:
        if t not in seen:
            seen.append(t)
    return seen[:40]


def _linear_latex(rows: list[Row]) -> str:
    """Readable fallback LaTeX from the text layer (structure such as limits is approximate)."""
    main = [r for r in rows if r.size >= 0.9 * max(q.size for q in rows)]
    text = " ".join(r.text for r in (main or rows))
    rep = {"≤": r"\le ", "≥": r"\ge ", "≠": r"\ne ", "∈": r"\in ", "∀": r"\forall ", "∃": r"\exists ",
           "←": r"\leftarrow ", "→": r"\rightarrow ", "⇒": r"\Rightarrow ", "⇔": r"\Leftrightarrow ", "¬": r"\neg ",
           "∧": r"\land ", "∨": r"\lor ", "×": r"\times ", "·": r"\cdot ", "−": "-", "∞": r"\infty ", "≈": r"\approx ",
           "∝": r"\propto ", "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ", "ϵ": r"\epsilon ",
           "ε": r"\varepsilon ", "θ": r"\theta ", "λ": r"\lambda ", "μ": r"\mu ", "π": r"\pi ", "σ": r"\sigma ",
           "τ": r"\tau ", "φ": r"\phi ", "ϕ": r"\phi ", "ω": r"\omega ", "Σ": r"\Sigma ", "Π": r"\Pi ", "Δ": r"\Delta ",
           "∑": r"\sum ", "∏": r"\prod ", "∫": r"\int ", "′": "'", "|": r"\mid ", UNKNOWN_GLYPH: r"\square "}
    for k, v in rep.items():
        text = text.replace(k, v)
    text = re.sub(r"\b(max|min|argmax|argmin|log|exp|lim|sup|inf)\b", r"\\\1", text)
    return text.strip()


def _sentence_with(text: str, term: str) -> str:
    sentences = SENTENCE_RE.split(text)
    words = [w for w in re.findall(r"[a-z0-9]+", term.lower()) if len(w) > 2] or [term.lower()]
    for s in sentences:
        low = s.lower()
        if all(w in low for w in words):
            return s.strip()[:600]
    return sentences[0].strip()[:600] if sentences else ""


def _term_case(raw: str, text: str) -> str:
    words = [re.escape(w) for w in raw.split()]
    if words:
        rx = re.compile(r"\b" + r"[\s\-]+".join(words) + r"\b", re.I)
        m = rx.search(text)
        if m:
            return re.sub(r"\s+", " ", m.group(0))
    return raw.lower() if raw.isupper() and len(raw) > 4 else raw
