import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

try:
    import fitz
except Exception:  # pragma: no cover
    fitz = None

try:
    from docling.document_converter import DocumentConverter
    from docling.chunking import HybridChunker
except Exception:  # pragma: no cover
    DocumentConverter = None
    HybridChunker = None

from transformers import AutoTokenizer

NOTES_AND_EXERCISES_KEYWORDS = [
    "bibliographical and historical notes",
    "bibliographical notes",
    "historical notes",
    "exercises",
    "summary",
]

FORMULA_MARKERS = [
    "=",
    "<=",
    ">=",
    "≈",
    "≠",
    "∈",
    "∑",
    "∏",
    "∀",
    "∃",
    "|",
    "f(",
    "g(",
    "h(",
    "P(",
    "Q(",
    "U(",
    "V(",
    "R(",
    "TD(",
    "A*",
    "IDA*",
    "alpha",
    "beta",
    "gamma",
]

VARIABLE_STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "for",
    "in",
    "to",
    "if",
    "then",
    "else",
    "and",
    "or",
    "not",
    "with",
    "by",
    "on",
    "as",
    "is",
    "are",
    "at",
    "from",
    "be",
    "this",
    "that",
    "there",
    "these",
    "those",
    "between",
    "because",
    "where",
    "when",
    "while",
    "we",
    "our",
    "chapter",
    "section",
    "page",
    "pages",
    "see",
    "book",
}

NOISE_HEADING_PATTERNS = [
    "third edition",
    "a modern approach",
    "contributing writers",
    "prentice hall",
    "upper saddle river",
    "new jersey",
    "copyright",
    "isbn",
    "published by",
    "pearson education",
    "contents",
    "preface",
    "new to this edition",
    "about the cover",
    "about the web site",
    "about the authors",
    "acknowledgments",
    "library of congress",
    "table of contents",
]


NOISE_CHUNK_PATTERNS = [
    r"\bisbn[-\s\d:x]{8,}",
    r"all rights reserved\b",
    r"manufactured in the united states",
    r"prentice hall is an imprint",
    r"pearson education",
    r"for loy, gordon, lucy",
    r"for kris, isabella, and juliet",
    r"library of congress cataloging-in-publication",
    r"permissions should be obtained from the publisher",
]

PROSE_NOISE_WORDS = {
    "cpu", "cpus", "transistor", "transistors", "ram", "disk", "processor",
    "speed", "author", "authors", "edition", "page", "pages",
    "chapter", "section", "figure", "table", "publisher", "copyright",
    "because", "between", "whereas", "which", "there", "these", "about",
    "could", "would", "should", "their", "always", "sometimes", "usually",
    "isbn", "prentice", "hall", "pearson"
}


def is_noise_chunk(text: str) -> bool:
    if not text or len(text.strip()) < 30:
        return True
    lowered = text.lower()
    for pat in NOISE_CHUNK_PATTERNS:
        if re.search(pat, lowered):
            return True
    return False


def sanitize_heading(raw_heading: str) -> str:
    if raw_heading is None:
        return ""
    heading = re.sub(r"\s+", " ", str(raw_heading)).strip()
    if not heading:
        return ""
    lowered = heading.lower()
    if any(pat in lowered for pat in NOISE_HEADING_PATTERNS):
        return ""
    if len(heading) < 3:
        return ""
    return heading


def extract_variable_names(formula: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_]*|[α-ωΑ-Ω]+", formula)
    ordered = []
    seen = set()
    for token in tokens:
        clean = token.strip()
        if not clean:
            continue
        if clean.lower() in VARIABLE_STOPWORDS:
            continue
        if clean in seen:
            continue
        seen.add(clean)
        ordered.append(clean)
    return ordered


def extract_formula_records(text: str) -> list[dict]:
    records = []
    seen = set()
    patterns = [
        r"[A-Za-zα-ω][A-Za-z0-9_α-ω]*\s*\([^)]*\)\s*(?:=|<=|>=|≈|≠)\s*[^.;\n]+",
        r"[A-Za-zα-ω][A-Za-z0-9_α-ω]*\s*\([^)]*\)\s*\|\s*[^.;\n]+",
        r"(?:[A-Za-zα-ω][A-Za-z0-9_α-ω]*\s*(?:=|<=|>=|≈|≠)\s*[^.;\n]+)",
    ]

    for line in text.splitlines():
        candidate_line = re.sub(r"\s+", " ", line).strip()
        if not candidate_line:
            continue

        matched = set()
        for pattern in patterns:
            for match in re.finditer(pattern, candidate_line, flags=re.IGNORECASE):
                candidate = match.group(0).strip()
                if len(candidate) < 3 or len(candidate) > 220:
                    continue
                if not re.search(r"(?:=|<=|>=|≈|≠|∈|∑|∏|∀|∃|\(|\|)", candidate):
                    continue
                if not re.fullmatch(r"[A-Za-z0-9\s\-_.,;:()=<>+*/\\^|\[\]{}'\"`≈≤≥≠∈∑∏∀∃αβγδθλμσπω]+", candidate):
                    continue
                if candidate not in matched:
                    matched.add(candidate)

        complete_candidates = [
            candidate
            for candidate in matched
            if not any(candidate != other and candidate in other for other in matched)
        ]
        for candidate in sorted(complete_candidates, key=len, reverse=True):
            cand_lower = candidate.lower()
            words = set(re.findall(r"\b[a-z]{3,}\b", cand_lower))
            if any(w in PROSE_NOISE_WORDS for w in words):
                continue
            if re.match(r"^(the|in|on|at|by|for|with|from|to|as|an)\b", cand_lower):
                continue
            if candidate in seen:
                continue
            variables = extract_variable_names(candidate)
            if len(variables) < 1:
                continue
            if len(candidate) > 220:
                continue
            record = {
                "formula": candidate,
                "variables": variables,
            }
            seen.add(candidate)
            records.append(record)
    return records


def extract_visual_assets_for_pdf(
    pdf_path: str,
    output_dir: str,
    chapter_index: int,
    page_numbers: Optional[list[int]] = None,
    page_offset: int = 0,
) -> list[dict]:
    if fitz is None:
        return []

    pdf_path = Path(pdf_path)
    chapter_dir = Path(output_dir) / "visual_assets" / f"ch_{chapter_index:02d}"
    chapter_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = chapter_dir / "assets_manifest.json"
    if manifest_file.exists():
        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached:
                return cached
        except Exception:
            pass

    doc = fitz.open(str(pdf_path))
    if page_numbers is None:
        page_numbers = list(range(1, doc.page_count + 1))

    assets = []
    for page_no in page_numbers:
        if page_no < 1 or page_no > doc.page_count:
            continue
        page = doc[page_no - 1]
        page_text = page.get_text("text")
        absolute_page = page_no + page_offset
        page_filename = f"page_{absolute_page:03d}_render.jpg"
        page_asset_path = chapter_dir / page_filename
        rendered_page = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        page_asset_path.write_bytes(rendered_page.tobytes("jpg", jpg_quality=82))
        assets.append({
            "chapter_index": chapter_index,
            "page": absolute_page,
            "pdf_page": page_no,
            "image_index": 0,
            "filename": page_filename,
            "storage_path": str(page_asset_path),
            "source_pdf": str(pdf_path),
            "asset_type": "page_render",
            "formula_like": bool(re.search(r"[=∑∏∀∃≤≥≠∈]|\b(?:f|g|h|P|Q|U|V|R)\s*\(", page_text)),
            "size": {"width": rendered_page.width, "height": rendered_page.height},
        })

        for image_idx, image in enumerate(page.get_images(full=True), start=1):
            xref = image[0]
            extracted = doc.extract_image(xref)
            if not extracted or not extracted.get("image"):
                continue
            extension = extracted.get("ext", "bin")
            filename = f"page_{absolute_page:03d}_img_{image_idx}.{extension}"
            asset_path = chapter_dir / filename
            asset_path.write_bytes(extracted["image"])

            formula_like = bool(
                any(marker in page_text for marker in FORMULA_MARKERS)
                or any(marker in filename for marker in ["formula", "equation", "math"])
            )

            assets.append({
                "chapter_index": chapter_index,
                "page": absolute_page,
                "pdf_page": page_no,
                "image_index": image_idx,
                "filename": filename,
                "storage_path": str(asset_path),
                "source_pdf": str(pdf_path),
                "asset_type": "embedded_image",
                "formula_like": formula_like,
                "size": {
                    "width": extracted.get("width"),
                    "height": extracted.get("height"),
                },
            })

    try:
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(assets, f, indent=2)
    except Exception:
        pass

    return assets


def classify_section_type(headings: list[str]) -> str:
    joined = " ".join(headings).lower()
    for kw in NOTES_AND_EXERCISES_KEYWORDS:
        if kw in joined:
            return "notes_or_exercises"
    return "core_text"


def extract_formulae(text: str) -> list[str]:
    formulae = []
    seen = set()
    for line in text.splitlines():
        candidate = line.strip()
        if len(candidate) < 3 or len(candidate) > 220:
            continue
        if not any(marker in candidate for marker in FORMULA_MARKERS):
            continue
        if re.fullmatch(r"[A-Za-z0-9\s\-_,.;:()=<>+*/\\^|\[\]{}'\"`≈≤≥≠∈∑∏∀∃]+", candidate):
            if any(token in candidate for token in ["=", "<=", ">=", "≈", "≠", "∈", "∑", "∏", "∀", "∃", "f(", "g(", "h(", "P(", "Q(", "U(", "V(", "R(", "TD(", "A*", "IDA*", "alpha", "beta"]) and candidate not in {"-", "--"}:
                norm = re.sub(r"\s+", " ", candidate)
                if norm not in seen:
                    seen.add(norm)
                    formulae.append(norm)
    return formulae


def clean_running_headers(text: str) -> str:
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
    max_chapters: Optional[int] = None,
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

    if DocumentConverter is None or HybridChunker is None:
        raise RuntimeError("docling is not installed or its chunking API is unavailable.")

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
        visual_assets = extract_visual_assets_for_pdf(
            ch_meta["pdf_file"],
            out_path,
            ch_idx,
            list(range(1, ch_meta["pdf_end_page"] - ch_meta["pdf_start_page"] + 2)),
            page_offset,
        )
        visual_by_page = defaultdict(list)
        for asset in visual_assets:
            visual_by_page[asset["page"]].append(asset)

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
                raw_text = clean_running_headers(getattr(raw_chunk, "text", ""))
                if len(raw_text.strip()) < 30:
                    continue

                raw_headings = list(getattr(getattr(raw_chunk, "meta", None), "headings", []) or [])
                sanitized_headings = []
                for h in raw_headings:
                    clean_h = sanitize_heading(h)
                    if clean_h:
                        sanitized_headings.append(clean_h)

                if not sanitized_headings or ch_title.lower() not in sanitized_headings[0].lower():
                    headings = [ch_title] + sanitized_headings
                else:
                    headings = sanitized_headings

                breadcrumb = " > ".join(headings)
                sec_type = classify_section_type(headings)

                local_pages = set()
                for item in getattr(getattr(raw_chunk, "meta", None), "doc_items", []) or []:
                    for prov in getattr(item, "prov", []) or []:
                        if hasattr(prov, "page_no"):
                            local_pages.add(int(prov.page_no))
                abs_pages = sorted([p + page_offset for p in local_pages]) if local_pages else [ch_meta["pdf_start_page"]]
                contextualized_text = f"[{breadcrumb}]\n{raw_text}"
                exact_formula_records = extract_formula_records(raw_text)
                formulae = [rec["formula"] for rec in exact_formula_records]
                variable_names = sorted({var for rec in exact_formula_records for var in rec["variables"]})
                chunk_visuals = []
                for page_num in abs_pages:
                    chunk_visuals.extend(visual_by_page.get(page_num, []))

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
                    "formulae": formulae,
                    "formula_records": exact_formula_records,
                    "variable_names": variable_names,
                    "image_assets": chunk_visuals,
                })

            with open(cache_file, "w", encoding="utf-8") as cf:
                json.dump(ch_chunks, cf, indent=2, ensure_ascii=False)

        for item in ch_chunks:
            if is_noise_chunk(item.get("raw_text", "")):
                continue

            headings = item.get("headings", [])
            if len(headings) <= 1:
                ch_title = item.get("chapter_title", "Chapter")
                headings = [ch_title, "Chapter Overview"]
                item["headings"] = headings
                item["breadcrumb"] = " > ".join(headings)
                item["parent_id"] = f"ch{item['chapter_index']:02d}::{item['breadcrumb']}"
                item["contextualized_text"] = f"[{item['breadcrumb']}]\n{item['raw_text']}"

            formula_records = extract_formula_records(item.get("raw_text", ""))
            item["formula_records"] = formula_records
            item["formulae"] = [record["formula"] for record in formula_records]
            item["variable_names"] = sorted({
                name for record in formula_records for name in record["variables"]
            })
            has_undecoded_formula = "<!-- formula-not-decoded -->" in item.get("raw_text", "")
            item["formula_extraction_status"] = (
                "visual_only" if has_undecoded_formula and not formula_records
                else "text_extracted" if formula_records
                else "not_detected"
            )
            item["image_assets"] = [
                asset
                for page_num in item.get("pages", [])
                for asset in visual_by_page.get(page_num, [])
            ]
            item["visual_formula_pages"] = item.get("pages", []) if has_undecoded_formula else []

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
                    "image_assets": [],
                    "formula_records": [],
                    "visual_formula_pages": set(),
                }
            parent_subsections[pid]["pages"].update(item["pages"])
            parent_subsections[pid]["texts"].append(item["raw_text"])
            parent_subsections[pid]["image_assets"].extend(item.get("image_assets", []))
            parent_subsections[pid]["formula_records"].extend(item.get("formula_records", []))
            parent_subsections[pid]["visual_formula_pages"].update(item.get("visual_formula_pages", []))

    chunks_jsonl_path = out_path / "chunks.jsonl"
    with open(chunks_jsonl_path, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    serializable_parents = {}
    for pid, pdata in parent_subsections.items():
        formula_records = []
        seen_formulae = set()
        for record in pdata["formula_records"]:
            formula = record.get("formula")
            if formula and formula not in seen_formulae:
                seen_formulae.add(formula)
                formula_records.append(record)

        image_assets = []
        seen_images = set()
        for asset in pdata["image_assets"]:
            key = asset.get("storage_path") or asset.get("filename")
            if not key:
                continue
            if key not in seen_images:
                seen_images.add(key)
                image_assets.append(asset)

        variable_names = sorted({var for rec in formula_records for var in rec.get("variables", [])})
        formulae = [rec["formula"] for rec in formula_records]
        serializable_parents[pid] = {
            "parent_id": pid,
            "chapter_index": pdata["chapter_index"],
            "chapter_title": pdata["chapter_title"],
            "breadcrumb": pdata["breadcrumb"],
            "section_type": pdata["section_type"],
            "pages": sorted(list(pdata["pages"])),
            "full_subsection_text": "\n\n".join(pdata["texts"]),
            "formulae": formulae,
            "formula_records": formula_records,
            "variable_names": variable_names,
            "image_assets": image_assets,
            "formula_extraction_status": (
                "visual_only" if pdata["visual_formula_pages"] and not formula_records
                else "text_extracted" if formula_records
                else "not_detected"
            ),
            "visual_formula_pages": sorted(pdata["visual_formula_pages"]),
        }

    parents_json_path = out_path / "parents.json"
    with open(parents_json_path, "w", encoding="utf-8") as f:
        json.dump(serializable_parents, f, indent=2, ensure_ascii=False)

    print(f"Done! Indexed {len(all_chunks)} child chunks across {len(serializable_parents)} parent subsections.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Parse AIMA chapters and chunk into parents/children.")
    parser.add_argument("--max-chapters", type=int, default=None, help="Limit number of chapters to process.")
    parser.add_argument("--force-rebuild", action="store_true", help="Clear chapter cache and re-parse.")
    args = parser.parse_args()

    if args.force_rebuild:
        import shutil
        cache_dir = Path("data/processed/chapter_cache")
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            print("Cleared chapter cache for fresh rebuild.")

    parse_chapters(max_chapters=args.max_chapters)
