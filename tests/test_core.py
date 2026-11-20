"""Unit tests for the pieces that guarantee exactness and provenance (no models, no network)."""
from bookrag.index.tokenize import structural_tokens, tokenize
from bookrag.ingest.formula_ocr import verify
from bookrag.ingest.parse import smart_title
from bookrag.retrieval.retriever import decompose
from bookrag.service import Context, StudyService


def test_tokenizer_notation_and_references():
    toks = tokenize("A* search uses f(n) = g(n) + h(n); see Equation (17.5) and Figure 3.11 in Section 17.2.1")
    assert "astar" in toks
    assert "eq17_5" in toks and "fig3_11" in toks
    assert {"s17", "s17_2", "s17_2_1"} <= set(toks)
    assert {"f", "g", "h", "n"} <= set(toks)  # single-letter variables are kept
    assert "alphabeta" in tokenize("alpha–beta pruning") and "alphabeta" in tokenize("α–β pruning")
    assert "gamma" in tokenize("γ max")
    t = tokenize("breadth-first search")
    assert "breadthfirst" in t and "breadth" in t


def test_structural_tokens_from_metadata():
    chunk = {"section_id": "aima3:17.2.1", "chapter_number": "17", "equation_ids": ["aima3:eq:17.5"],
             "figure_ids": ["aima3:fig:17.4"], "pages": [{"pdf": 670, "label": "652"}], "kind": "text", "text": ""}
    toks = structural_tokens(chunk)
    assert {"s17_2_1", "ch17", "eq17_5", "fig17_4", "p652"} <= set(toks)


def test_decompose_compare_questions():
    assert decompose("Compare value iteration and policy iteration")[:2] == ["value iteration", "policy iteration"]
    subs = decompose("What is the difference between filtering and smoothing?")
    assert "filtering" in subs and "smoothing" in subs
    assert decompose("What is A* search?") == ["What is A* search?"]


def test_formula_verification_accepts_exact_and_rejects_misreads():
    text_layer = "⟨?⟩ U(s) = R(s) + γ max P(s′ | s, a)U(s′) . a∈A(s) s′"
    good = r"U ( s ) = R ( s ) + \gamma \max _ { a \in A ( s ) } \sum _ { s ^ { \prime } } P ( s ^ { \prime } \, | \, s , a ) U ( s ^ { \prime } ) \, ."
    ok, score = verify(good, text_layer)
    assert ok and score == 1.0
    bad = good.replace("R ( s )", "r ( s )")  # wrong variable name must fail
    assert not verify(bad, text_layer)[0]


def test_smart_title():
    assert smart_title("VALUE ITERATION") == "Value Iteration"
    assert smart_title("AI: THE PRESENT AND FUTURE") == "AI: The Present and Future"
    assert smart_title("PARTIALLY OBSERVABLE MDPS") == "Partially Observable MDPs"
    assert smart_title("Mixed Case stays") == "Mixed Case stays"


def test_finalize_resolves_placeholders_and_drops_unknown_citations():
    svc = StudyService.__new__(StudyService)  # finalize needs no models
    ctx = Context(
        sources=[{"label": "S1"}, {"label": "S2"}],
        equations=[{"label": "E1", "eq_id": "aima3:eq:17.5"}],
        figures=[{"label": "F1", "fig_id": "aima3:fig:17.4"}],
    )
    out = svc.finalize("The utility obeys {{E1}} [S1]. Made up [S9]. See {{F1}} and {{E7}}.", ctx)
    assert "[[eq:aima3:eq:17.5]]" in out["answer_markdown"]
    assert "[[fig:aima3:fig:17.4]]" in out["answer_markdown"]
    assert "[S9]" not in out["answer_markdown"] and "{{E7}}" not in out["answer_markdown"]
    assert out["used_sources"] == ["S1"] and out["dropped_citations"] == ["S9"]
    assert "aima3:eq:17.5" in out["equations"]
    alt = svc.finalize("Shown in [F1] and [E1].", ctx)  # bracket form some models emit
    assert "[[fig:aima3:fig:17.4]]" in alt["answer_markdown"] and "[[eq:aima3:eq:17.5]]" in alt["answer_markdown"]
    nib = svc.finalize("NOT_IN_BOOK: The sources discuss search only.", ctx)
    assert nib["not_in_book"] and "search" in nib["message"]


def test_grouped_citations_become_single_badges():
    n = StudyService.normalize_citations
    assert n("a [S7, S10] b") == "a [S7][S10] b"
    assert n("[S1, 2]") == "[S1][S2]"
    assert n("[S1-S3]") == "[S1][S2][S3]"
    assert n("[S2; S4] [S1 and S3] [Source 5]") == "[S2][S4] [S1][S3] [S5]"
    assert n("see [E3] and [F2]") == "see [E3] and [F2]"  # placeholders untouched


def test_abstention_is_clean_and_partial_answers_survive():
    svc = StudyService.__new__(StudyService)
    ctx = Context(sources=[{"label": f"S{i}", "equation_ids": []} for i in range(1, 11)])
    # full abstention: no sentinel, no quiz, no citations or markdown in the notice
    out = svc.finalize("NOT_IN_BOOK: The sources cover functionalism [S8], not DQN.\n\n### Check yourself\n"
                       "1. What does functionalism say a mental state is [S8]?", ctx)
    assert out["not_in_book"] and out["answer_markdown"] == ""
    assert "[S" not in out["message"] and "Check yourself" not in out["message"] and "#" not in out["message"]
    # partial: answer kept, grouped citations split, inline sentinel becomes a readable note
    out = svc.finalize("Skolem functions depend on x [S3, S7].\n\nNOT_IN_BOOK: the occur check is not described.", ctx)
    assert not out["not_in_book"] and out["used_sources"] == ["S3", "S7"]
    assert "NOT_IN_BOOK" not in out["answer_markdown"] and "[S3][S7]" in out["answer_markdown"]
    assert "Not covered in the passages found" in out["answer_markdown"]
    out = svc.finalize("Minimax backs up values [S2].\n\nAlphaGo doesn't appear to be covered in this book [S1][S8].", ctx)
    assert out["answer_markdown"].endswith("covered in this book.") and out["used_sources"] == ["S2"]


def test_math_inside_code_spans_becomes_plain_symbols():
    from bookrag.service import code_span_math

    assert code_span_math(r"In `MAX-VALUE(state, $\alpha$, $\beta$)` we prune") == "In `MAX-VALUE(state, α, β)` we prune"
    assert code_span_math(r"`$v \leftarrow \text{MAX}(v, x)$`") == "`v ← MAX(v, x)`"
    # math outside code and fenced blocks are left alone
    assert code_span_math(r"$\alpha$ and `MIN-VALUE`") == r"$\alpha$ and `MIN-VALUE`"
    assert code_span_math("```\nv <- $x$\n```") == "```\nv <- $x$\n```"


def test_split_compound_questions():
    from bookrag.retrieval.retriever import split_compound

    parts = split_compound("When converting sentences to CNF, why must existential variables be replaced by Skolem "
                           "functions, and what happens during unification if the occurs check is omitted?")
    assert len(parts) == 2 and "occurs check" in parts[1]
    parts = split_compound("Why is policy evaluation linear, whereas the Bellman update in value iteration is "
                           "nonlinear, and how does modified policy iteration approximate this step?")
    assert len(parts) == 3
    assert split_compound("What is A* search?") == ["What is A* search?"]
    assert split_compound("How does alpha-beta pruning work and is it optimal?") == ["How does alpha-beta pruning work and is it optimal?"]


def test_multi_part_questions_are_not_comparisons():
    q = ("In Chapter 5, how does alpha-beta prune branches; and in Chapter 21, how does Q-learning differ from "
         "SARSA; and how does the textbook combine these in AlphaGo?")
    assert StudyService.detect_mode(q) == "explain"
    assert StudyService.detect_mode("Compare value iteration and policy iteration") == "compare"
    from bookrag.retrieval.retriever import split_compound

    parts = split_compound(q)
    assert len(parts) == 3 and parts[1].startswith("in Chapter 21") and "AlphaGo" in parts[2]
