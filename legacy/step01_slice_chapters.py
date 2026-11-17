import json
import re
from pathlib import Path

import fitz

SKIP_LEVEL1_PATTERNS = [
    r"^cover",
    r"^title",
    r"^copyright",
    r"^preface",
    r"^about the authors",
    r"^contents",
    r"^table of contents",
    r"^bibliography",
    r"^index",
    r"^references",
]


def should_skip_top_section(title: str) -> bool:
    t = title.strip().lower()
    return any(re.search(pat, t) for pat in SKIP_LEVEL1_PATTERNS)


def extract_manual_contents(doc: fitz.Document):
    entries = []
    for page_num in range(min(30, doc.page_count)):
        page = doc.load_page(page_num)
        text = page.get_text("text")
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()]
        for i in range(len(lines) - 2):
            candidate_id = lines[i]
            candidate_title = lines[i + 1]
            candidate_page = lines[i + 2]
            if re.fullmatch(r"\d+", candidate_id) and re.fullmatch(r"\d+", candidate_page):
                if candidate_title and not re.match(r"^\d+\.?\d*$", candidate_title):
                    title = candidate_title
                    if title.lower() in {"contents", "artificial intelligence", "problem-solving", "knowledge, reasoning, and planning"}:
                        continue
                    entries.append({
                        "level": 1 if candidate_id.isdigit() else 0,
                        "title": title,
                        "start_pdf_page": int(candidate_page),
                    })
    return entries


def slice_book_into_chapters(pdf_path: str, output_dir: str = "data/chapters"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    toc = doc.get_toc()

    if not toc:
        raw_entries = extract_manual_contents(doc)
        if not raw_entries:
            raise ValueError("PDF has no embedded TOC and manual front-matter detection failed.")
    else:
        raw_entries = []
        has_parts = any(re.match(r"^part\s+[ivx\d]+", item[1].strip().lower()) for item in toc if item[0] == 1)
        chapter_level = 2 if has_parts else 1
        for idx, (level, title, page_num) in enumerate(toc):
            if level <= chapter_level:
                raw_entries.append({"level": level, "title": title.strip(), "start_pdf_page": page_num})

    chapters_manifest = []
    current_part = "General"

    for i, entry in enumerate(raw_entries):
        title = entry["title"]
        if re.match(r"^part\s+[ivx\d]+", title.lower()):
            current_part = title
            continue

        if should_skip_top_section(title):
            print(f"[SKIP NOISE] {title} (starts at PDF page {entry['start_pdf_page']})")
            continue

        start_page = entry["start_pdf_page"]
        if i + 1 < len(raw_entries):
            end_page = raw_entries[i + 1]["start_pdf_page"] - 1
        else:
            end_page = len(doc)

        if end_page < start_page:
            end_page = start_page

        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", title.lower()).strip("_")[:60]
        chapter_filename = f"ch_{len(chapters_manifest)+1:02d}_{safe_name}.pdf"
        chapter_filepath = out_path / chapter_filename

        sub_doc = fitz.open()
        sub_doc.insert_pdf(doc, from_page=start_page - 1, to_page=end_page - 1)
        sub_doc.save(str(chapter_filepath))
        sub_doc.close()

        meta = {
            "chapter_index": len(chapters_manifest) + 1,
            "part_title": current_part,
            "chapter_title": title,
            "pdf_file": str(chapter_filepath),
            "pdf_start_page": start_page,
            "pdf_end_page": end_page,
        }
        chapters_manifest.append(meta)
        print(f"[SAVED] {chapter_filename} | Pages {start_page}-{end_page} | {title}")

    manifest_path = out_path / "chapters_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(chapters_manifest, f, indent=2)

    print(f"\nSaved {len(chapters_manifest)} clean chapters to {manifest_path}")


if __name__ == "__main__":
    slice_book_into_chapters(r"D:\AI Book RAG\Artificial Intelligence_ A Modern Approach.pdf")
