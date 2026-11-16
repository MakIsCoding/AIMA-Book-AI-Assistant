import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Callable
from urllib import error, request
from urllib.parse import quote

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"))


class BookCitation(BaseModel):
    breadcrumb: str = Field(description="Exact Chapter > Section > Subsection path from context")
    pages: list[int] = Field(description="Exact page numbers where this concept appears")
    key_quote_or_formula: str = Field(description="Short verbatim quote, equation, or pseudocode line from the text")
    image_paths: list[str] = Field(default_factory=list, description="Exact image assets that support the citation, if any were extracted")


class StudyResponse(BaseModel):
    is_answered_by_book: bool = Field(description="False if the provided AIMA sections do not contain the answer")
    explanation_markdown: str = Field(description="Clear, rigorous explanation using ONLY Russell & Norvig terminology and notation")
    citations: list[BookCitation] = Field(description="Exact provenance for every major claim")
    practice_questions: list[str] = Field(description="2-3 self-test study questions derived strictly from these sections")


STUDY_SYSTEM_PROMPT = """You are a strict study tutor for 'Artificial Intelligence: A Modern Approach' (Russell & Norvig).
RULES:
1. Rely EXCLUSIVELY on the provided Parent Subsection contexts. Do NOT introduce external definitions, external notation, or unstated assumptions.
2. Preserve Russell & Norvig's exact mathematical notation (e.g., f(n) = g(n) + h(n), Bellman updates, P(X | e)).
3. Every explanation paragraph MUST correspond to a citation with its exact breadcrumb and page numbers.
4. If the user asks for a formula or equation, you may only quote or explain formulas that appear verbatim in the VERIFIED_FORMULAE list or in the exact source text.
5. Never invent, approximate, or predict a formula. If the source sections do not contain a formula, say so explicitly.
6. If the retrieved sections do not answer the user's question, set is_answered_by_book=False and state which sections were searched.
7. If FORMULA_EXTRACTION_STATUS is visual_only, do not transcribe or reconstruct the equation; direct the student to the exact source-page image.
8. If the retrieved context contains visual assets, reference their exact paths and pages so the calling application can display them.
9. For questions asking for an equation, formula, or evaluation function, include an exact matching VERIFIED_FORMULAE entry when one is available.
10. Return only a valid JSON object matching the required StudyResponse fields."""


def build_llm_user_prompt(user_query: str, parent_contexts: list[dict]) -> str:
    blocks = []
    for idx, p in enumerate(parent_contexts, start=1):
        pages_str = ", ".join(map(str, p["pages"]))
        formula_block = ""
        formula_status = _effective_formula_status(p)
        if p.get("formulae") and formula_status != "visual_only":
            formula_block = "VERIFIED_FORMULAE:\n" + "\n".join(f"- {f}" for f in p["formulae"][:10]) + "\n"
        image_block = ""
        if p.get("image_assets"):
            image_block = "VISUAL_ASSETS:\n" + "\n".join(
                f"- page {img['page']}: {img['storage_path']}" for img in p["image_assets"][:10]
            ) + "\n"
        visual_formula_pages = ", ".join(map(str, p.get("visual_formula_pages", []))) or "none"
        blocks.append(
            f"=== SOURCE {idx} ===\n"
            f"BREADCRUMB: {p['breadcrumb']}\n"
            f"PAGES: {pages_str}\n"
            f"FORMULA_EXTRACTION_STATUS: {formula_status}\n"
            f"VISUAL_FORMULA_PAGES: {visual_formula_pages}\n"
            f"{formula_block}"
            f"{image_block}"
            f"TEXT:\n{p['full_subsection_text']}\n"
        )
    sources_text = "\n".join(blocks)
    return f"STUDENT QUESTION:\n{user_query}\n\nBOOK SUBSECTIONS:\n{sources_text}"


def _normalize_evidence_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_formula_question(query: str) -> bool:
    return bool(re.search(
        r"\b(formula|equation|expression|identity|mathematical)\b|\bevaluation\s+function\b",
        query,
        re.IGNORECASE,
    ))


def _effective_formula_status(source: dict) -> str:
    if "<!-- formula-not-decoded -->" in source.get("full_subsection_text", ""):
        return "visual_only"
    return source.get("formula_extraction_status", "unknown")


def _parse_response_payload(response: Any) -> StudyResponse:
    if isinstance(response, StudyResponse):
        return response
    if isinstance(response, str):
        response = json.loads(response)
    if hasattr(StudyResponse, "model_validate"):
        return StudyResponse.model_validate(response)
    return StudyResponse.parse_obj(response)


def _study_response_json_schema() -> dict:
    citation_schema = {
        "type": "OBJECT",
        "properties": {
            "breadcrumb": {"type": "STRING"},
            "pages": {"type": "ARRAY", "items": {"type": "INTEGER"}},
            "key_quote_or_formula": {"type": "STRING"},
            "image_paths": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["breadcrumb", "pages", "key_quote_or_formula", "image_paths"],
    }
    return {
        "type": "OBJECT",
        "properties": {
            "is_answered_by_book": {"type": "BOOLEAN"},
            "explanation_markdown": {"type": "STRING"},
            "citations": {"type": "ARRAY", "items": citation_schema},
            "practice_questions": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": [
            "is_answered_by_book",
            "explanation_markdown",
            "citations",
            "practice_questions",
        ],
    }


class GeminiGenerator:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: int = 90,
        max_retries: int = 2,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key or self.api_key == "replace_with_your_new_key":
            raise RuntimeError("Replace the GEMINI_API_KEY placeholder in .env before requesting an answer.")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        request_body = json.dumps({
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "responseSchema": _study_response_json_schema(),
            },
        }).encode("utf-8")
        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{quote(self.model, safe='-_.')}:generateContent"
        )
        retryable_statuses = {408, 429, 500, 502, 503, 504}
        for attempt in range(self.max_retries + 1):
            api_request = request.Request(
                endpoint,
                data=request_body,
                headers={
                    "x-goog-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with request.urlopen(api_request, timeout=self.timeout_seconds) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except error.HTTPError as exc:
                if exc.code not in retryable_statuses or attempt >= self.max_retries:
                    raise RuntimeError(f"Gemini returned HTTP {exc.code}.") from exc
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = min(8.0, max(0.0, float(retry_after))) if retry_after else 2 ** attempt
                except ValueError:
                    delay = 2 ** attempt
                time.sleep(delay + random.uniform(0.0, 0.25))
            except (error.URLError, TimeoutError) as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError("Could not connect to the Gemini API.") from exc
                time.sleep((2 ** attempt) + random.uniform(0.0, 0.25))

        try:
            parts = payload["candidates"][0]["content"]["parts"]
            content = "".join(part.get("text", "") for part in parts)
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise RuntimeError("Gemini returned no usable text candidate.") from exc
        if not content.strip():
            raise RuntimeError("Gemini returned empty content.")
        return content


def validate_study_response(
    response: Any,
    user_query: str,
    parent_contexts: list[dict],
) -> StudyResponse:
    """Reject response citations and mathematical claims unsupported by retrieved sources."""
    parsed = _parse_response_payload(response)
    source_by_breadcrumb = {source["breadcrumb"]: source for source in parent_contexts}
    if parsed.is_answered_by_book and not parsed.citations:
        raise ValueError("An answered response must cite at least one retrieved source.")

    normalized_sources = {
        breadcrumb: _normalize_evidence_text(
            source.get("full_subsection_text", "") + "\n" + "\n".join(source.get("formulae", []))
        )
        for breadcrumb, source in source_by_breadcrumb.items()
    }
    formula_question = _is_formula_question(user_query)
    cited_sources = []

    for citation in parsed.citations:
        source = source_by_breadcrumb.get(citation.breadcrumb)
        if source is None:
            raise ValueError(f"Citation is not in retrieved context: {citation.breadcrumb}")
        if not set(citation.pages).issubset(set(source.get("pages", []))):
            raise ValueError(f"Citation pages are not supported by source: {citation.breadcrumb}")

        evidence = _normalize_evidence_text(citation.key_quote_or_formula)
        if evidence and evidence not in normalized_sources[citation.breadcrumb]:
            raise ValueError(f"Citation quote is not verbatim source text: {citation.breadcrumb}")

        allowed_images = {
            asset.get("storage_path")
            for asset in source.get("image_assets", [])
            if asset.get("storage_path")
        }
        if not set(citation.image_paths).issubset(allowed_images):
            raise ValueError(f"Citation contains an image path outside its source: {citation.breadcrumb}")

        if formula_question and _effective_formula_status(source) == "visual_only":
            visual_pages = set(source.get("visual_formula_pages", []))
            citation_visual_pages = {
                asset.get("page")
                for asset in source.get("image_assets", [])
                if asset.get("storage_path") in citation.image_paths
            }
            if not visual_pages.intersection(citation_visual_pages):
                raise ValueError("A visual-only formula citation must include its exact source-page image.")
        cited_sources.append(source)

    if formula_question:
        available_formulas = {
            _normalize_evidence_text(formula)
            for source in cited_sources
            if _effective_formula_status(source) != "visual_only"
            for formula in source.get("formulae", [])
        }
        normalized_explanation = _normalize_evidence_text(parsed.explanation_markdown.replace("$", ""))
        if available_formulas and not any(formula in normalized_explanation for formula in available_formulas):
            raise ValueError("A formula question must include an exact verified formula from the cited source.")
        available_text = " ".join(
            _normalize_evidence_text(source.get("full_subsection_text", ""))
            for source in cited_sources
        )
        for line in parsed.explanation_markdown.splitlines():
            cleaned_line = line.replace("$", "").strip()
            for match in re.finditer(
                r"[A-Za-zα-ω][A-Za-z0-9_α-ω]*(?:\([^)]*\))?\s*(?:=|<=|>=|≈|≠|∈)\s*[^.;\n]+",
                cleaned_line,
            ):
                candidate = _normalize_evidence_text(match.group(0))
                if candidate not in available_formulas and candidate not in available_text:
                    raise ValueError(f"Formula is not verified by retrieved source text: {candidate}")

    return parsed


def answer_question(
    retriever: Any,
    user_query: str,
    generate_structured_response: Callable[[str, str], Any] | None = None,
    final_k: int = 6,
) -> dict:
    """Retrieve, prompt a provider adapter, and validate its structured answer."""
    retrieval = retriever.search(user_query, final_k=final_k)
    parent_contexts = retrieval.get("parent_contexts", [])
    if not parent_contexts:
        return {
            "response": StudyResponse(
                is_answered_by_book=False,
                explanation_markdown="The retrieved book sections do not contain enough evidence to answer this question.",
                citations=[],
                practice_questions=[],
            ),
            "retrieval": retrieval,
        }

    prompt = build_llm_user_prompt(user_query, parent_contexts)
    generator = generate_structured_response or GeminiGenerator()
    generated = generator(STUDY_SYSTEM_PROMPT, prompt)
    try:
        response = validate_study_response(generated, user_query, parent_contexts)
    except ValueError as validation_error:
        repair_prompt = (
            f"{prompt}\n\n"
            "RESPONSE REPAIR REQUIRED: Your previous response failed source validation. "
            f"Validation issue: {validation_error}\n"
            "Regenerate the complete JSON response using only the listed sources. "
            "Use exact source quotes and formulas, and do not reconstruct visual-only equations."
        )
        generated = generator(STUDY_SYSTEM_PROMPT, repair_prompt)
        response = validate_study_response(generated, user_query, parent_contexts)
    return {"response": response, "retrieval": retrieval}
