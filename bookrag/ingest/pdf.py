"""Low-level PDF reading: spans -> visual rows, plus book-wide typographic statistics.

Nothing here is specific to one book. Body font, text column, margin zone and
heading sizes are all learned from character-weighted statistics over the PDF.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field

import pymupdf

LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
    "ﬅ": "st", "ﬆ": "st", " ": " ", " ": " ", " ": " ", " ": " ",
}
UNKNOWN_GLYPH = "⟨?⟩"  # ⟨?⟩ marks glyphs whose identity the PDF does not record

# Font families that carry mathematics in TeX/MathType/Word output. Text-italic
# TeX fonts (CMTI) are deliberately absent: books use them for prose and pseudocode.
MATH_FONT_RE = re.compile(
    r"(^|\+)(CMMI|CMSY|CMEX|CMR\d|CMBX|MSBM|MSAM|EUFM|EUSM|EUEX|RSFS|LMMath|LatinModernMath|"
    r"STIX|XITS|CambriaMath|Cambria-Math|Asana|TeXGyre\w*Math|Symbol|MTExtra|MTSY|MT-Extra|"
    r"MathematicalPi|Euclid|Math)",
    re.IGNORECASE,
)
BOLD_RE = re.compile(r"bold|black|heavy|semibold|demi|\bbx", re.IGNORECASE)
ITALIC_RE = re.compile(r"italic|oblique|\bti\d|\bit\b|cmti|cmmi", re.IGNORECASE)


def clean_text(text: str) -> str:
    out = []
    for ch in text:
        if ch in LIGATURES:
            out.append(LIGATURES[ch])
        elif ord(ch) < 0x20 or 0xE000 <= ord(ch) <= 0xF8FF:
            out.append(UNKNOWN_GLYPH)
        else:
            out.append(ch)
    return "".join(out)


def font_family(font: str) -> str:
    name = font.split("+")[-1]
    name = re.sub(r"[-,](Roman|Regular|Bold|Italic|BoldItalic|Oblique|BoldOblique|Narrow|MT|PS)+$", "", name)
    name = re.sub(r"(PSMT|MT|PS)$", "", name)
    return re.sub(r"\d+$", "", name)


@dataclass
class Span:
    text: str
    font: str
    size: float
    bbox: tuple[float, float, float, float]
    origin_y: float
    bold: bool
    italic: bool
    is_math: bool
    color: int = 0

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def x1(self) -> float:
        return self.bbox[2]


@dataclass
class Row:
    """One visual line of text: spans that share a baseline within one zone of the page."""

    page: int
    spans: list[Span]
    zone: str = "body"  # body | margin
    role: str = ""  # filled by the parser: header, footer, heading, caption, equation, figure, body, ...
    text: str = ""  # rendered text with scripts
    meta: dict = field(default_factory=dict)

    @property
    def x0(self) -> float:
        return min(s.bbox[0] for s in self.spans)

    @property
    def y0(self) -> float:
        return min(s.bbox[1] for s in self.spans)

    @property
    def x1(self) -> float:
        return max(s.bbox[2] for s in self.spans)

    @property
    def y1(self) -> float:
        return max(s.bbox[3] for s in self.spans)

    @property
    def bbox(self) -> list[float]:
        return [round(self.x0, 1), round(self.y0, 1), round(self.x1, 1), round(self.y1, 1)]

    @property
    def size(self) -> float:
        """Dominant font size, weighted by character count."""
        weights: Counter = Counter()
        for s in self.spans:
            weights[round(s.size, 1)] += len(s.text.strip()) or 1
        return weights.most_common(1)[0][0]

    @property
    def plain(self) -> str:
        """Text with spacing restored but without ^{..}/_{..} script markup."""
        out = ""
        prev = None
        for s in self.spans:
            if prev is not None and s.x0 - prev.x1 > 0.2 * max(prev.size, s.size) and not out.endswith(" "):
                out += " "
            out += s.text
            prev = s
        return re.sub(r"\s+", " ", out).strip()

    @property
    def math_fraction(self) -> float:
        total = sum(len(s.text.strip()) for s in self.spans) or 1
        return sum(len(s.text.strip()) for s in self.spans if s.is_math) / total

    @property
    def all_bold(self) -> bool:
        chars = [s for s in self.spans if s.text.strip()]
        return bool(chars) and all(s.bold for s in chars)

    @property
    def first_bold(self) -> bool:
        chars = [s for s in self.spans if s.text.strip()]
        return bool(chars) and chars[0].bold


@dataclass
class BookStyle:
    body_size: float
    body_family: str
    col_x0: float  # left edge of the main text column (mode of paragraph line starts)
    col_x1: float  # right edge of justified lines
    line_height: float
    page_width: float
    page_height: float
    two_column: bool = False

    def is_body_like(self, row: Row) -> bool:
        return abs(row.size - self.body_size) <= 0.06 * self.body_size


def page_spans(page: pymupdf.Page, body_family: str | None = None) -> list[list[Span]]:
    """Return pymupdf lines as lists of Span, skipping empty spans."""
    lines = []
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    for block in data["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            if line.get("dir", (1, 0))[0] < 0.9:  # rotated text: axis labels inside figures
                continue
            spans = [_to_span(s, body_family) for s in line["spans"] if _has_glyph(s["text"])]
            if spans:
                lines.append(spans)
    return lines


def _has_glyph(text: str) -> bool:
    # Subset math fonts often re-encode glyphs (a big sum sign arrives as "\x0c"), so control
    # characters count as visible glyphs rather than whitespace.
    return any((not c.isspace()) or (ord(c) < 0x20 and c not in "\t\n\r ") for c in text)


def _to_span(s: dict, body_family: str | None) -> Span:
    font = s["font"]
    fam = font_family(font)
    is_math = bool(MATH_FONT_RE.search(font.split("+")[-1])) and fam != body_family
    flags = s.get("flags", 0)
    return Span(
        text=clean_text(s["text"]),
        font=font,
        size=round(s["size"], 2),
        bbox=tuple(s["bbox"]),
        origin_y=s["origin"][1],
        bold=bool(flags & 16) or bool(BOLD_RE.search(font)),
        italic=bool(flags & 2) or bool(ITALIC_RE.search(font)),
        is_math=is_math,
        color=s.get("color", 0),
    )


def learn_style(doc: pymupdf.Document, sample_pages: list[int] | None = None) -> BookStyle:
    """Learn body font, column and line metrics from a page sample."""
    n = doc.page_count
    pages = sample_pages or list(range(min(20, n // 10), n - n // 10, max(1, n // 120)))
    size_weight: Counter = Counter()
    fam_weight: Counter = Counter()
    for p in pages:
        for spans in page_spans(doc[p]):
            for s in spans:
                size_weight[round(s.size, 1)] += len(s.text)
                fam_weight[font_family(s.font)] += len(s.text)
    body_size = size_weight.most_common(1)[0][0]
    body_family = fam_weight.most_common(1)[0][0]

    starts: Counter = Counter()
    ends: Counter = Counter()
    gaps: list[float] = []
    for p in pages:
        prev = None
        for spans in page_spans(doc[p], body_family):
            line_size = max(s.size for s in spans)
            if abs(line_size - body_size) > 0.1:
                continue
            starts[round(min(s.x0 for s in spans))] += 1
            ends[round(max(s.x1 for s in spans))] += 1
            y = spans[0].origin_y
            if prev is not None and 0 < y - prev < 3 * body_size:
                gaps.append(y - prev)
            prev = y
    col_x0 = float(starts.most_common(1)[0][0])
    col_x1 = float(ends.most_common(1)[0][0])
    rect = doc[pages[0]].rect
    # Two-column books show two dominant line-start clusters roughly half a page apart.
    two_col = False
    common = [x for x, c in starts.most_common(4) if c > 0.25 * starts.most_common(1)[0][1]]
    if len(common) >= 2 and max(common) - min(common) > rect.width * 0.35:
        two_col = True
        col_x0 = float(min(common))
    line_height = statistics.median(gaps) if gaps else body_size * 1.25
    return BookStyle(
        body_size=body_size,
        body_family=body_family,
        col_x0=col_x0,
        col_x1=col_x1,
        line_height=line_height,
        page_width=rect.width,
        page_height=rect.height,
        two_column=two_col,
    )


def build_rows(page_index: int, lines: list[list[Span]], style: BookStyle) -> list[Row]:
    """Merge pymupdf lines that share a baseline (same zone) into visual rows."""
    margin_limit = style.col_x0 - 0.5 * style.body_size
    items = sorted(lines, key=lambda sp: (min(s.bbox[1] for s in sp), min(s.x0 for s in sp)))
    rows: list[Row] = []
    for spans in items:
        x0 = min(s.x0 for s in spans)
        x1 = max(s.x1 for s in spans)
        y0 = min(s.bbox[1] for s in spans)
        y1 = max(s.bbox[3] for s in spans)
        size = max(s.size for s in spans)
        zone = "margin" if (x1 <= margin_limit and size < 0.85 * style.body_size) else "body"
        target = None
        for row in reversed(rows[-6:]):
            if row.zone != zone:
                continue
            overlap = min(row.y1, y1) - max(row.y0, y0)
            smaller = min(row.y1 - row.y0, y1 - y0) or 1
            if overlap / smaller < 0.55:
                continue
            gap = max(x0 - row.x1, row.x0 - x1)
            if gap < 2.2 * style.body_size:
                target = row
                break
        if target is None:
            rows.append(Row(page=page_index, spans=list(spans), zone=zone))
        else:
            target.spans.extend(spans)
            target.spans.sort(key=lambda s: s.x0)
    for row in rows:
        row.text = render_row(row, style)
    rows.sort(key=lambda r: (round(r.y0), r.x0))
    return rows


def render_row(row: Row, style: BookStyle) -> str:
    """Join spans into text, rebuilding super/subscripts from size and baseline offset.

    "b" + small raised "d+1" becomes b^{d+1}; "U" + small lowered "i" becomes U_{i}.
    Raised digits after prose (footnote markers) are dropped.
    """
    spans = row.spans
    if not spans:
        return ""
    base = max(spans, key=lambda s: (s.size >= 0.9 * row.size, len(s.text)))
    base_size = base.size
    baseline = statistics.median([s.origin_y for s in spans if s.size >= 0.9 * base_size] or [base.origin_y])
    parts: list[str] = []
    prev: Span | None = None
    prev_role = "base"
    group: list[str] = []

    def flush():
        nonlocal group
        if group:
            body = "".join(group).strip()
            if prev_role == "sup":
                parts.append(f"^{{{body}}}" if len(body) > 1 else f"^{body}")
            elif prev_role == "sub":
                parts.append(f"_{{{body}}}" if len(body) > 1 else f"_{body}")
            group = []

    for s in spans:
        role = "base"
        if s.size < 0.86 * base_size:
            dy = s.origin_y - baseline
            if dy < -0.12 * base_size:
                role = "sup"
            elif dy > 0.08 * base_size:
                role = "sub"
        gap = (s.x0 - prev.x1) if prev else 0.0
        if role == "sup" and not s.is_math and s.text.strip().isdigit() and prev is not None and not prev.is_math:
            # footnote marker printed in the text font
            flush()
            prev_role = "base"
            prev = s
            continue
        if role != prev_role:
            flush()
            if role == "base" and gap > 0.2 * base_size and parts and not parts[-1].endswith(" "):
                parts.append(" ")
            prev_role = role
        elif prev is not None and gap > 0.2 * base_size:
            (group if role != "base" else parts).append(" ")
        if role == "base":
            parts.append(s.text)
        else:
            group.append(s.text)
        prev = s
    flush()
    text = "".join(parts)
    text = re.sub(r"\^\{?(′+|″|‴)\}?", r"\1", text)  # primes are typeset raised; keep them as s′
    # An unlabelled big-operator glyph that carries limits (e.g. ⟨?⟩^T_{t=1}) is a summation sign.
    text = re.sub(re.escape(UNKNOWN_GLYPH) + r"(?=[\^_])", "∑", text)
    return re.sub(r"[ \t]+", " ", text).strip()
