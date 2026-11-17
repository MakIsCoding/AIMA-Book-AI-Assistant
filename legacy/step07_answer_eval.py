import argparse
import json
import re
from pathlib import Path

from step04_retriever import AIMARetriever
from step05_study_assistant import answer_question


def citation_matches(response, gold_substring: str) -> bool:
    target = gold_substring.casefold()
    return any(target in citation.breadcrumb.casefold() for citation in response.citations)


def summarize_error(error: Exception) -> str:
    message = str(error)
    http_match = re.search(r"Gemini returned HTTP (\d+)", message)
    if http_match:
        return f"Gemini HTTP {http_match.group(1)}"
    if isinstance(error, TimeoutError) or "timed out" in message.casefold():
        return "request timed out"
    if isinstance(error, ValueError):
        return "source validation failed"
    return type(error).__name__


def run_answer_evaluation(
    eval_file: str = "data/eval_questions.json",
    limit: int = 3,
    final_k: int = 1,
) -> dict:
    with open(eval_file, "r", encoding="utf-8") as file:
        questions = json.load(file)
    if limit > 0:
        questions = questions[:limit]

    retriever = AIMARetriever()
    passed = 0
    results = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        gold_target = item["gold_breadcrumb_substring"]
        try:
            result = answer_question(retriever, question, final_k=final_k)
            response = result["response"]
            answered = response.is_answered_by_book
            citation_hit = citation_matches(response, gold_target)
            error_type = None
        except Exception as exc:
            answered = False
            citation_hit = False
            error_summary = summarize_error(exc)
        else:
            error_summary = None

        succeeded = answered and citation_hit
        passed += int(succeeded)
        results.append({
            "question": question,
            "expected_citation": gold_target,
            "answered_by_book": answered,
            "gold_citation_found": citation_hit,
            "error": error_summary,
            "passed": succeeded,
        })
        status = "PASS" if succeeded else "FAIL"
        details = f"answered={answered} gold_citation={citation_hit}"
        if error_summary:
            details += f" error={error_summary}"
        print(f"[{status}] {index}/{len(questions)} {details}: {question}")

    total = len(questions)
    report = {
        "total": total,
        "passed": passed,
        "answer_and_citation_rate": passed / total if total else 0.0,
        "results": results,
    }
    print(f"ANSWER EVAL: {passed}/{total} passed ({report['answer_and_citation_rate']:.1%})")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate live grounded answers against gold AIMA subsections.")
    parser.add_argument("--eval-file", default="data/eval_questions.json")
    parser.add_argument("--limit", type=int, default=3, help="Number of live API questions; use 0 for all")
    parser.add_argument("--final-k", type=int, default=1, help="Retrieved parent sections passed to answer generation")
    arguments = parser.parse_args()
    report = run_answer_evaluation(arguments.eval_file, arguments.limit, arguments.final_k)
    raise SystemExit(0 if report["passed"] == report["total"] else 1)