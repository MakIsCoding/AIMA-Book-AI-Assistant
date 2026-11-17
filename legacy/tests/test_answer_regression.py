import unittest
import json
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError

from step05_study_assistant import (
    BookCitation,
    STUDY_SYSTEM_PROMPT,
    GeminiGenerator,
    StudyResponse,
    answer_question,
    build_llm_user_prompt,
    validate_study_response,
)
from web_app import VISUAL_ASSETS_DIR, prepare_answer_payload
from step07_answer_eval import citation_matches, summarize_error


def text_formula_source():
    breadcrumb = "Solving Problems by Searching > 3.5.2 A* search"
    formula = "f(n) = g(n) + h(n)"
    return {
        "parent_id": "ch03::astar",
        "breadcrumb": breadcrumb,
        "pages": [112, 113],
        "full_subsection_text": (
            "A* evaluates nodes by combining g(n) and h(n). "
            f"The evaluation function is {formula}."
        ),
        "formulae": [formula],
        "formula_records": [{"formula": formula, "variables": ["f", "g", "h", "n"]}],
        "formula_extraction_status": "text_extracted",
        "visual_formula_pages": [],
        "image_assets": [],
    }


def visual_formula_source():
    breadcrumb = "Making Complex Decisions > 17.2.1 The Bellman equation for utilities"
    image_path = "data/processed/visual_assets/ch_16/page_671_render.jpg"
    return {
        "parent_id": "ch16::bellman",
        "breadcrumb": breadcrumb,
        "pages": [671],
        "full_subsection_text": (
            "The utility of a state is given by\n"
            "<!-- formula-not-decoded -->\n"
            "This is called the Bellman equation."
        ),
        "formulae": ["Equation (17.2)"],
        "formula_records": [{"formula": "Equation (17.2)", "variables": ["Equation"]}],
        "formula_extraction_status": "text_extracted",
        "visual_formula_pages": [671],
        "image_assets": [{
            "page": 671,
            "storage_path": image_path,
            "asset_type": "page_render",
            "size": {"width": 818, "height": 1065},
        }],
    }


def response_for(source, explanation, quote, image_paths=None, pages=None, answered=True):
    return {
        "is_answered_by_book": answered,
        "explanation_markdown": explanation,
        "citations": [{
            "breadcrumb": source["breadcrumb"],
            "pages": pages if pages is not None else source["pages"],
            "key_quote_or_formula": quote,
            "image_paths": image_paths or [],
        }] if answered else [],
        "practice_questions": [],
    }


class AnswerValidationTests(unittest.TestCase):
    def test_text_formula_answer_requires_exact_extracted_formula(self):
        source = text_formula_source()
        answer = response_for(
            source,
            "The evaluation function is f(n) = g(n) + h(n).",
            "The evaluation function is f(n) = g(n) + h(n).",
        )

        validated = validate_study_response(answer, "What is the A* evaluation function?", [source])

        self.assertTrue(validated.is_answered_by_book)

    def test_formula_question_rejects_answer_that_omits_formula(self):
        source = text_formula_source()
        answer = response_for(
            source,
            "A* ranks each node by its estimated total cost.",
            "A* evaluates nodes by combining g(n) and h(n).",
        )

        with self.assertRaisesRegex(ValueError, "must include an exact verified formula"):
            validate_study_response(answer, "What is the A* evaluation function?", [source])

    def test_formula_question_rejects_invented_equation(self):
        source = text_formula_source()
        answer = response_for(
            source,
            "The evaluation function is f(n) = g(n) - h(n).",
            source["formulae"][0],
        )

        with self.assertRaisesRegex(ValueError, "must include an exact verified formula"):
            validate_study_response(answer, "What is the A* evaluation function?", [source])

    def test_visual_only_formula_requires_exact_source_page_image(self):
        source = visual_formula_source()
        exact_quote = "This is called the Bellman equation."
        answer = response_for(
            source,
            "The equation is printed on the cited source page; it is not transcribed from extracted text.",
            exact_quote,
            image_paths=[source["image_assets"][0]["storage_path"]],
        )

        validated = validate_study_response(answer, "What is the Bellman equation?", [source])

        self.assertTrue(validated.is_answered_by_book)
        prompt = build_llm_user_prompt("What is the Bellman equation?", [source])
        self.assertIn("FORMULA_EXTRACTION_STATUS: visual_only", prompt)
        self.assertNotIn("VERIFIED_FORMULAE:", prompt)

    def test_visual_only_formula_rejects_reconstruction(self):
        source = visual_formula_source()
        answer = response_for(
            source,
            "The equation is U(s) = R(s) + gamma.",
            "This is called the Bellman equation.",
            image_paths=[source["image_assets"][0]["storage_path"]],
        )

        with self.assertRaisesRegex(ValueError, "Formula is not verified"):
            validate_study_response(answer, "What is the Bellman equation?", [source])

    def test_rejects_quote_from_outside_source(self):
        source = text_formula_source()
        answer = response_for(source, "Explanation.", "A quote that is not in the source.")

        with self.assertRaisesRegex(ValueError, "not verbatim source text"):
            validate_study_response(answer, "Explain A*", [source])

    def test_rejects_page_outside_cited_parent(self):
        source = text_formula_source()
        answer = response_for(
            source,
            "Explanation.",
            "A* evaluates nodes by combining g(n) and h(n).",
            pages=[999],
        )

        with self.assertRaisesRegex(ValueError, "Citation pages are not supported"):
            validate_study_response(answer, "Explain A*", [source])

    def test_unsupported_response_can_have_no_citations(self):
        source = text_formula_source()
        answer = response_for(source, "The retrieved text does not answer this.", "", answered=False)

        validated = validate_study_response(answer, "Who won the 2024 election?", [source])

        self.assertFalse(validated.is_answered_by_book)
        self.assertEqual(validated.citations, [])


class AnswerAssemblyTests(unittest.TestCase):
    def test_answer_question_stitches_parent_context_without_live_api(self):
        source = text_formula_source()
        expected_answer = response_for(
            source,
            "The evaluation function is f(n) = g(n) + h(n).",
            "The evaluation function is f(n) = g(n) + h(n).",
        )
        calls = []

        class StubRetriever:
            def search(self, query, final_k):
                self.query = query
                self.final_k = final_k
                return {"parent_contexts": [source], "top_chunks": [], "pool_chunks": []}

        def fake_generator(system_prompt, user_prompt):
            calls.append((system_prompt, user_prompt))
            return expected_answer

        result = answer_question(
            StubRetriever(),
            "What is the A* evaluation function?",
            generate_structured_response=fake_generator,
            final_k=1,
        )

        self.assertTrue(result["response"].is_answered_by_book)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], STUDY_SYSTEM_PROMPT)
        self.assertIn(source["breadcrumb"], calls[0][1])
        self.assertIn("PAGES: 112, 113", calls[0][1])

    def test_validation_failure_gets_one_grounded_repair_attempt(self):
        source = text_formula_source()
        invalid_answer = response_for(
            source,
            "The evaluation function is f(n) = g(n) - h(n).",
            source["formulae"][0],
        )
        valid_answer = response_for(
            source,
            "The evaluation function is f(n) = g(n) + h(n).",
            source["formulae"][0],
        )
        generated_responses = iter([invalid_answer, valid_answer])
        prompts = []

        class StubRetriever:
            def search(self, query, final_k):
                return {"parent_contexts": [source], "top_chunks": [], "pool_chunks": []}

        def fake_generator(system_prompt, user_prompt):
            prompts.append(user_prompt)
            return next(generated_responses)

        result = answer_question(
            StubRetriever(),
            "What is the A* evaluation function?",
            generate_structured_response=fake_generator,
            final_k=1,
        )

        self.assertTrue(result["response"].is_answered_by_book)
        self.assertEqual(len(prompts), 2)
        self.assertIn("RESPONSE REPAIR REQUIRED", prompts[1])
        self.assertIn("must include an exact verified formula", prompts[1])

    def test_invalid_answer_is_still_rejected_after_single_repair(self):
        source = text_formula_source()
        invalid_answer = response_for(
            source,
            "The evaluation function is f(n) = g(n) - h(n).",
            source["formulae"][0],
        )
        calls = []

        class StubRetriever:
            def search(self, query, final_k):
                return {"parent_contexts": [source], "top_chunks": [], "pool_chunks": []}

        def fake_generator(system_prompt, user_prompt):
            calls.append(user_prompt)
            return invalid_answer

        with self.assertRaisesRegex(ValueError, "must include an exact verified formula"):
            answer_question(
                StubRetriever(),
                "What is the A* evaluation function?",
                generate_structured_response=fake_generator,
                final_k=1,
            )
        self.assertEqual(len(calls), 2)

    def test_no_retrieved_parents_skips_generator_and_refuses_answer(self):
        class EmptyRetriever:
            def search(self, query, final_k):
                return {"parent_contexts": [], "top_chunks": [], "pool_chunks": []}

        def unexpected_generator(system_prompt, user_prompt):
            self.fail("Generator must not be called without retrieved sources")

        result = answer_question(
            EmptyRetriever(),
            "Question with no matches",
            generate_structured_response=unexpected_generator,
        )

        self.assertFalse(result["response"].is_answered_by_book)
        self.assertEqual(result["response"].citations, [])


class ImagePayloadTests(unittest.TestCase):
    def test_drops_mask_images_and_preserves_page_specific_alt_text(self):
        source = visual_formula_source()
        render_path = source["image_assets"][0]["storage_path"]
        mask_path = str(VISUAL_ASSETS_DIR / "test" / "page_671_mask.png")
        source["image_assets"].append({
            "page": 671,
            "storage_path": mask_path,
            "asset_type": "embedded_image",
            "size": {"width": 1, "height": 1},
        })
        response = StudyResponse(
            is_answered_by_book=True,
            explanation_markdown="Consult the source page for the exact visual equation.",
            citations=[BookCitation(
                breadcrumb=source["breadcrumb"],
                pages=[671],
                key_quote_or_formula="This is called the Bellman equation.",
                image_paths=[render_path, mask_path],
            )],
            practice_questions=[],
        )

        payload = prepare_answer_payload({
            "response": response,
            "retrieval": {"parent_contexts": [source]},
        })

        citation = payload["citations"][0]
        self.assertEqual(len(citation["images"]), 1)
        self.assertEqual(citation["images"][0]["page"], 671)
        self.assertIn("book page 671", citation["images"][0]["alt"])
        self.assertEqual(citation["image_paths"], ["/assets/ch_16/page_671_render.jpg"])


class AnswerEvaluationTests(unittest.TestCase):
    def test_gold_citation_match_is_case_insensitive(self):
        class Citation:
            breadcrumb = "Constraint Satisfaction Problems > 6.2.2 Arc Consistency"

        class Response:
            citations = [Citation()]

        self.assertTrue(citation_matches(Response(), "arc consistency"))
        self.assertFalse(citation_matches(Response(), "Bayesian Networks"))

    def test_provider_errors_are_summarized_without_response_contents(self):
        self.assertEqual(summarize_error(RuntimeError("Gemini returned HTTP 503.")), "Gemini HTTP 503")
        self.assertEqual(summarize_error(TimeoutError("read timed out")), "request timed out")
        self.assertEqual(summarize_error(ValueError("bad citation")), "source validation failed")


class GeminiRetryTests(unittest.TestCase):
    def test_retries_transient_503_and_returns_structured_text(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "candidates": [{"content": {"parts": [{"text": json.dumps({"ok": True})}]}}]
                }).encode("utf-8")

        overloaded = HTTPError(
            url="https://example.invalid",
            code=503,
            msg="Unavailable",
            hdrs={},
            fp=BytesIO(b""),
        )
        generator = GeminiGenerator(api_key="test-key", model="gemini-3.8-flash", max_retries=1)
        with patch("step05_study_assistant.request.urlopen", side_effect=[overloaded, FakeResponse()]) as urlopen:
            with patch("step05_study_assistant.time.sleep") as sleep:
                result = generator("system", "user")

        self.assertEqual(json.loads(result), {"ok": True})
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once()

    def test_does_not_retry_nontransient_http_errors(self):
        bad_request = HTTPError(
            url="https://example.invalid",
            code=400,
            msg="Bad Request",
            hdrs={},
            fp=BytesIO(b""),
        )
        generator = GeminiGenerator(api_key="test-key", model="gemini-3.8-flash", max_retries=2)
        with patch("step05_study_assistant.request.urlopen", side_effect=bad_request) as urlopen:
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                generator("system", "user")
        self.assertEqual(urlopen.call_count, 1)


if __name__ == "__main__":
    unittest.main()