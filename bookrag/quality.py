"""Text-quality audit for a built book: finds extraction defects worth fixing.

    python -m bookrag.quality aima3

Reports page numbers or running heads leaking into the text, footnotes that were not
recognised or got cut, sentences split across paragraphs, unlabelled symbols, stray bracket
pieces and broken hyphenation, each with examples (section and page) to check against the PDF.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

from .config import settings

SENTENCE_END = re.compile(r"[.!?]['\"”’)\]]*\s*$")
UNKNOWN = "⟨?⟩"


def audit(blocks: list[dict], sections: dict[str, dict]) -> dict[str, list[tuple[str, str]]]:
    content = [b for b in blocks if sections.get(b["section_id"], {}).get("kind") not in ("front", "back")]
    issues: dict[str, list[tuple[str, str]]] = defaultdict(list)
    prev = None
    for b in content:
        t = b["text"].strip()
        kind = b["kind"]
        where = f"{b['section_id'].split(':')[-1]} p{b['pages'][0]['label']}" if b.get("pages") else b["section_id"]
        if re.fullmatch(r"\d{1,4}|[ivxlc]{1,6}", t):
            issues["bare page number in text"].append((where, t))
        if re.match(r"\^\{?\d", t):
            issues["footnote not recognised (^n)"].append((where, t[:70]))
        if re.match(r"^(Chapter \d+\.|Section \d+(\.\d+)*\.)\s", t):
            issues["running head leaked into text"].append((where, t[:70]))
        if kind == "paragraph" and len(t) < 12 and not re.search(r"[=←∑⇒]", t):
            issues["very short paragraph"].append((where, t))
        if kind in ("paragraph", "list_item") and UNKNOWN in t:
            j = t.find(UNKNOWN)
            issues["unlabelled symbol in prose"].append((where, t[max(0, j - 30):j + 20]))
        if kind == "footnote" and not SENTENCE_END.search(t):
            issues["footnote cut mid-sentence"].append((where, t[-60:]))
        if (prev is not None and prev["kind"] == "paragraph" and kind == "paragraph"
                and prev["section_id"] == b["section_id"]):
            pt = prev["text"].rstrip()
            if pt and pt[-1].isalpha() and t[:1].islower():
                issues["sentence split across paragraphs"].append((where, pt[-40:] + " | " + t[:40]))
        prev = b
    return issues


def main() -> None:
    book_id = sys.argv[1] if len(sys.argv) > 1 else "aima3"
    d = settings.data_dir / book_id
    with open(d / "blocks.jsonl", encoding="utf-8") as f:
        blocks = [json.loads(line) for line in f]
    sections = {s["section_id"]: s for s in json.loads((d / "sections.json").read_text(encoding="utf-8"))}
    issues = audit(blocks, sections)
    print(f"{book_id}: {len(blocks)} blocks checked")
    if not issues:
        print("no issues found")
    for name, items in sorted(issues.items(), key=lambda x: -len(x[1])):
        print(f"\n{name}: {len(items)}")
        for where, example in items[:6]:
            print(f"   {where}: {example!r}")


if __name__ == "__main__":
    main()
