"""Exact equations: crop each display equation, OCR it to LaTeX, verify against the PDF text layer.

The PDF text layer has the true glyphs (variable names, digits, Greek letters, operators)
but not the 2-D structure; a formula OCR model has the structure but can misread glyphs.
We accept OCR LaTeX as *verified* only when its rendered characters agree with the
text layer, so variable names are exactly the book's.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf

from ..schema import Equation
from .pdf import UNKNOWN_GLYPH

IGNORED = set(" \t\n.,;·⋯…•~") | {UNKNOWN_GLYPH} | set("⎛⎜⎝⎞⎟⎠⎡⎢⎣⎤⎥⎦⎧⎨⎩⎪⎫⎬⎭")
STRUCTURAL = set("()[]{}|‖/√∑∏∫⟨⟩⌊⌋⌈⌉")
LATEX_NOISE = [
    (re.compile(r"\\begin\{(array|matrix|pmatrix|bmatrix|aligned|align\*?|cases|gathered|split)\}(\s*\{[^}]*\})?"), " "),
    (re.compile(r"\\end\{[a-z*]+\}"), " "),
    (re.compile(r"\\(left|right|big|Big|bigg|Bigg)[lr]?\b"), " "),
    (re.compile(r"\\(mathbf|mathrm|mathit|mathcal|mathsf|mathtt|boldsymbol|bm|operatorname|textbf|textit|textrm|text|mbox)\s*"), ""),
    (re.compile(r"\\colon"), ":"),
    (re.compile(r"\\(neg|lnot)\b"), "¬"),
    (re.compile(r"\\models\b"), "|="),
    (re.compile(r"\\vDash\b"), "|="),
    (re.compile(r"\\vdash\b"), "⊢"),
    (re.compile(r"\\arg\s*\\(max|min)\b"), r"arg\1 "),
    (re.compile(r"\\(land|wedge)\b"), "∧"),
    (re.compile(r"\\(lor|vee)\b"), "∨"),
    (re.compile(r"\\(quad|qquad|,|;|!|:| )"), " "),
    (re.compile(r"\\(cdots|ldots|dots|dotsc|dotsb|vdots|ddots)"), " "),
    (re.compile(r"&|\\\\"), " "),
]
SYMBOL_EQUIV = {"−": "-", "–": "-", "′": "'", "’": "'", "∗": "*", "ϵ": "ε", "ϕ": "φ", "∶": ":", "≔": ":=", "⋆": "*"}


def render_crop(page: pymupdf.Page, bbox: list[float], path: Path, scale: float = 3.0) -> None:
    rect = pymupdf.Rect(bbox) & page.rect
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect, alpha=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(path))


def _chars(text: str) -> Counter:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    for a, b in SYMBOL_EQUIV.items():
        text = text.replace(a, b)
    text = text.replace(UNKNOWN_GLYPH, "")
    text = re.sub(r"[\^_{}ˆ˜¯]", "", text)
    return Counter(c for c in text if c not in IGNORED)


def latex_to_text(latex: str) -> str:
    from pylatexenc.latex2text import LatexNodes2Text

    for rx, rep in LATEX_NOISE:
        latex = rx.sub(rep, latex)
    try:
        return LatexNodes2Text().latex_to_text(latex)
    except Exception:
        return latex


def _hallucinated(latex: str) -> bool:
    """Repetition loops are the typical failure of small VLM decoders."""
    toks = latex.split()
    return len(toks) > 40 and len(set(toks)) / len(toks) < 0.15


def diff(latex: str, text_layer: str) -> tuple[dict, dict]:
    ocr, ref = _chars(latex_to_text(latex)), _chars(text_layer)
    return dict(ref - ocr), dict(ocr - ref)


def verify(latex: str, text_layer: str) -> tuple[bool, float]:
    """Character agreement between OCR LaTeX (rendered) and the text layer.

    recall: every glyph the PDF stores must appear in the OCR output;
    precision: every letter/digit the OCR produced must exist in the PDF.
    """
    rendered = latex_to_text(latex)
    ocr = _chars(rendered)
    ref = _chars(text_layer)
    if not ref:
        return False, 0.0
    ref_core = Counter({c: n for c, n in ref.items() if c not in STRUCTURAL})
    hit = sum(min(n, ocr.get(c, 0)) for c, n in ref_core.items())
    recall = hit / max(1, sum(ref_core.values()))
    ocr_alnum = Counter({c: n for c, n in ocr.items() if c.isalnum()})
    ref_alnum = Counter({c: n for c, n in ref.items() if c.isalnum()})
    precision = sum(min(n, ref_alnum.get(c, 0)) for c, n in ocr_alnum.items()) / max(1, sum(ocr_alnum.values()))
    score = 2 * recall * precision / max(1e-9, recall + precision)
    return (recall >= 0.97 and precision >= 0.97), round(score, 4)


class CodeFormulaOCR:
    """docling-project/CodeFormulaV2 run directly on equation crops."""

    repo_id = "docling-project/CodeFormulaV2"

    def __init__(self, device: str | None = None, batch_size: int = 4):  # 4 fits a 4 GB GPU without spilling
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        path = snapshot_download(self.repo_id)
        self.processor = AutoProcessor.from_pretrained(path)
        from ..config import settings

        dtype = torch.float16 if (self.device == "cuda" and settings.fp16) else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(path, torch_dtype=dtype).to(self.device).eval()
        self.max_len = self.processor.tokenizer.model_max_length
        self.batch_size = batch_size
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "<formula>"}]}]
        self.prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)

    def __call__(self, images: list) -> list[str]:
        import torch

        out: list[str] = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i : i + self.batch_size]
            inputs = self.processor(text=[self.prompt] * len(batch), images=batch, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                ids = self.model.generate(**inputs, max_new_tokens=min(400, self.max_len - inputs.input_ids.shape[1]),
                                          do_sample=False, use_cache=True)
            texts = self.processor.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=False)
            for t in texts:
                t = t.split("<end_of_utterance>")[0]
                for tok in ("</formula>", "<formula>", "<loc_0><loc_0><loc_500><loc_500>"):
                    t = t.replace(tok, "")
                t = re.sub(r"<loc_\d+>", "", t)
                out.append(t.strip())
        return out


def clip_text_layer(page: pymupdf.Page, bbox: list[float]) -> str:
    """Every glyph whose centre lies in the crop, i.e. exactly what the OCR model sees."""
    from .pdf import clean_text

    rect = pymupdf.Rect(bbox)
    out = []
    for block in page.get_text("rawdict", clip=rect)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                chars = []
                for ch in span["chars"]:
                    x0, y0, x1, y1 = ch["bbox"]
                    if rect.contains(pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)):
                        chars.append(ch["c"])
                if chars:
                    out.append(clean_text("".join(chars)))
    text = " ".join(out)
    return re.sub(r"\(\d+(\.\d+)*[a-z]?\)\s*$", "", text.strip())  # drop the equation tag


def ocr_equations(doc: pymupdf.Document, equations: list[Equation], book_dir: Path, use_ocr: bool = True,
                  log=print) -> dict:
    """Render a crop for every equation; OCR + verify when a model is available."""
    import json

    from PIL import Image

    stats = Counter()
    cache_path = book_dir / "ocr_cache.json"
    cache: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    if not cache and (book_dir / "equations.json").exists():  # seed from a previous build
        for old in json.loads((book_dir / "equations.json").read_text(encoding="utf-8")):
            if old.get("latex_source") == "ocr":
                cache[_ckey(old["page"]["pdf"], old["bbox"])] = old["latex"]

    def accept(eq: Equation, latex: str) -> None:
        if not latex:
            stats["empty"] += 1
            return
        glyphs = clip_text_layer(doc[eq.page.pdf], eq.bbox) or eq.text_layer
        ok, score = verify(latex, glyphs)
        eq.verification_score = score
        if ok:
            eq.latex, eq.latex_source, eq.verified = latex, "ocr", True
            stats["verified"] += 1
        elif score >= 0.9 and not _hallucinated(latex):
            eq.latex, eq.latex_source = latex, "ocr"  # structurally better; UI shows it with the crop
            stats["ocr_unverified"] += 1
        else:
            stats["layout_fallback"] += 1

    images, todo = [], []
    for eq in equations:
        rel = Path("assets") / "eq" / (re.sub(r"[^A-Za-z0-9._-]+", "_", eq.eq_id.split(":", 1)[1]) + ".png")
        path = book_dir / rel
        if not path.exists():
            render_crop(doc[eq.page.pdf], eq.bbox, path)
        eq.image = rel.as_posix()
        key = _ckey(eq.page.pdf, eq.bbox)
        if use_ocr and key in cache:
            accept(eq, cache[key])
            stats["from_cache"] += 1
        elif use_ocr:
            # the model is trained on ~120 dpi crops
            pix = doc[eq.page.pdf].get_pixmap(matrix=pymupdf.Matrix(1.67, 1.67), clip=pymupdf.Rect(eq.bbox), alpha=False)
            images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
            todo.append(eq)
    if not use_ocr or not todo:
        return dict(stats)
    ocr = CodeFormulaOCR()
    log(f"[formula-ocr] {len(todo)} equations on {ocr.device} ({stats['from_cache']} from cache)")
    step = 64
    for i in range(0, len(todo), step):
        latexes = ocr(images[i : i + step])
        for eq, latex in zip(todo[i : i + step], latexes):
            cache[_ckey(eq.page.pdf, eq.bbox)] = latex
            accept(eq, latex)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        log(f"[formula-ocr] {min(i + step, len(todo))}/{len(todo)} {dict(stats)}")
    return dict(stats)


def _ckey(pdf_page: int, bbox: list[float]) -> str:
    return f"{pdf_page}:" + ",".join(f"{v:.0f}" for v in bbox)
