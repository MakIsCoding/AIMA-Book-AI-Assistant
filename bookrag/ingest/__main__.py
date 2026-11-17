"""python -m bookrag.ingest books/<book>.toml [--no-ocr] [--index]"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from pathlib import Path

import pymupdf

from ..config import ROOT, settings
from ..schema import BookMeta
from .chunker import Chunker
from .formula_ocr import ocr_equations, render_crop
from .parse import BookParser
from .pdf import learn_style

INGEST_VERSION = "2.0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_jsonl(path: Path, items) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(it.model_dump_json() + "\n")


def write_json(path: Path, items) -> None:
    path.write_text(json.dumps([it.model_dump() for it in items], ensure_ascii=False, indent=1), encoding="utf-8")


def ingest(profile_path: Path, use_ocr: bool = True, log=print) -> Path:
    profile = tomllib.loads(profile_path.read_text(encoding="utf-8"))
    pdf_path = Path(profile["pdf"])
    if not pdf_path.is_absolute():
        pdf_path = (ROOT / pdf_path).resolve()
    book_id = profile["book_id"]
    out = settings.data_dir / book_id
    out.mkdir(parents=True, exist_ok=True)
    import shutil

    for stale in ("assets", "cache"):  # ids can change between runs; crops are cheap to re-render
        shutil.rmtree(out / stale, ignore_errors=True)
    t0 = time.time()

    doc = pymupdf.open(pdf_path)
    style = learn_style(doc)
    log(f"[style] body {style.body_size}pt {style.body_family}, column {style.col_x0:.0f}-{style.col_x1:.0f}, "
        f"two-column={style.two_column}")
    parser = BookParser(doc, style, book_id, set(profile.get("skip_pdf_pages", [])))
    res = parser.parse()
    log(f"[parse] {json.dumps({k: v for k, v in res.report.items() if not isinstance(v, list)})}")

    book = BookMeta(
        book_id=book_id, title=profile["title"], subtitle=profile.get("subtitle", ""),
        authors=profile.get("authors", []), edition=profile.get("edition", ""), year=profile.get("year"),
        publisher=profile.get("publisher", ""), isbn=profile.get("isbn", ""), source_file=pdf_path.name,
        source_sha256=sha256(pdf_path), pdf_page_count=doc.page_count, page_labels=res.page_labels,
        ingest_version=INGEST_VERSION,
    )

    for f in res.figures:
        rel = Path("assets") / "fig" / (f.fig_id.split(":", 1)[1].replace(":", "_").replace("@", "_") + ".png")
        if not (out / rel).exists():
            render_crop(doc[f.page.pdf], f.bbox, out / rel, scale=2.0)
        f.image = rel.as_posix()
    ocr_stats = ocr_equations(doc, res.equations, out, use_ocr=use_ocr and profile.get("formula_ocr", True), log=log)
    res.report["formula_ocr"] = ocr_stats

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(settings.embed_model)

    def count(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    chunks = Chunker(book, res.sections, res.blocks, res.equations, res.figures, count).build()
    res.report["chunks"] = len(chunks)
    res.report["chunk_kinds"] = {k: sum(1 for c in chunks if c.kind == k) for k in {c.kind for c in chunks}}
    res.report["max_chunk_tokens"] = max(c.n_tokens + count(c.header) for c in chunks)

    (out / "book.json").write_text(book.model_dump_json(indent=1), encoding="utf-8")
    write_json(out / "sections.json", res.sections)
    write_jsonl(out / "blocks.jsonl", res.blocks)
    write_json(out / "equations.json", res.equations)
    write_json(out / "figures.json", res.figures)
    write_json(out / "terms.json", res.terms)
    write_jsonl(out / "chunks.jsonl", chunks)
    res.report["seconds"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(res.report, indent=1), encoding="utf-8")
    (out / "report.md").write_text(render_report(book, res), encoding="utf-8")
    log(f"[done] {len(chunks)} chunks -> {out}  ({res.report['seconds']}s). Review {out / 'report.md'}")
    return out


def render_report(book: BookMeta, res) -> str:
    """Human checklist: does the detected structure match the printed table of contents?"""
    lines = [f"# Ingestion report: {book.title} ({book.edition} ed.)", ""]
    r = res.report
    for k in ("chapters", "sections", "numbered_headings", "blocks", "equations", "numbered_equations", "figures",
              "algorithms", "exercises", "key_terms", "chunks", "formula_ocr", "chunk_kinds", "max_chunk_tokens"):
        if k in r:
            lines.append(f"- **{k}**: {r[k]}")
    missing = r.get("toc_entries_not_found_in_body", [])
    lines += ["", f"## Contents entries not found in the body: {len(missing)}", ", ".join(missing) or "none", "",
              "## Chapters", "", "| # | Title | Part | Pages | Sections |", "|---|---|---|---|---|"]
    for s in res.sections:
        if s.level == 1:
            lines.append(f"| {s.number} | {s.title} | {s.part} | {s.start.label if s.start else ''}–{s.end.label if s.end else ''} | {len(s.children)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest a book PDF into structured, cited chunks.")
    ap.add_argument("profile", type=Path)
    ap.add_argument("--no-ocr", action="store_true", help="skip formula OCR (equations keep text-layer LaTeX)")
    ap.add_argument("--index", action="store_true", help="build BM25 + dense indexes afterwards")
    args = ap.parse_args()
    out = ingest(args.profile, use_ocr=not args.no_ocr)
    if args.index:
        from ..index.build import build_index

        build_index(out)


if __name__ == "__main__":
    main()
