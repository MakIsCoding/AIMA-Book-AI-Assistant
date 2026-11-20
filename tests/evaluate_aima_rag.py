"""End-to-end evaluation of the RAG pipeline on reasoning questions (retrieval + answers).

    .venv\\Scripts\\python tests\\evaluate_aima_rag.py                    # retrieval only (fast, no AI calls)
    .venv\\Scripts\\python tests\\evaluate_aima_rag.py --answers          # + generate and check every answer
    .venv\\Scripts\\python tests\\evaluate_aima_rag.py --answers --judge  # + an AI grader (uses more quota)
    .venv\\Scripts\\python tests\\evaluate_aima_rag.py --ids B2,B5 --answers --show

Question bank: eval/aima3_reasoning.json. Each question lists the book sections that each of its parts
needs ("parts"), optional figures/equations/pages that must reach the model, and what a good answer
must mention ("must": every group needs one regex match) or must not ("must_not"). "expect" is
answer | partial | abstain.

Checks
  retrieval   every part has a passage from a gold section in the context the model sees;
              listed figures, equations, pages and chunks are present
  answer      the expected behaviour (answer / partial with a "not covered" note / clean abstention),
              concept groups present, nothing forbidden
  format      no grouped citations ([S7, S10]), no NOT_IN_BOOK sentinel, no quiz on an abstention,
              every cited source appears in "Where this comes from", no citations to unknown sources
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bookrag  # noqa: E402,F401  (keeps caches/temp on the project drive)

GROUPED_CITE = re.compile(r"\[\s*S\d+(?:\s*(?:,|;|-|–|—|and)\s*S?\d+)+\s*\]", re.I)
NOT_COVERED = re.compile(
    r"not (?:\w+ ){0,3}(?:covered|cover|discuss|mention|describe|address|explain|include)|"
    r"(?:doesn't|does not|do not|don't) (?:\w+ ){0,3}(?:cover|discuss|mention|describe|address|explain|include)|"
    r"no (?:information|mention|discussion)|isn't (?:covered|discussed|mentioned)|outside (?:the scope|what)", re.I)

JUDGE_SYSTEM = """You grade answers from a study assistant that must answer ONLY from the textbook
"Artificial Intelligence: A Modern Approach" (3rd edition) excerpts it retrieved. Grade the ANSWER to the QUESTION.
Score 1-5: 5 = answers every part correctly and completely with good reasoning; 4 = minor gaps; 3 = one part
weak or missing; 2 = mostly missing or wrong; 1 = fails or refuses although the book covers it.
For questions whose topic the book does not cover, 5 = clean refusal without inventing content.
Return JSON only."""
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer"},
        "all_parts_answered": {"type": "boolean"},
        "unsupported_or_outside_claims": {"type": "boolean"},
        "comment": {"type": "string"},
    },
    "required": ["score", "all_parts_answered", "unsupported_or_outside_claims", "comment"],
}


def sec_num(section_id: str) -> str:
    return section_id.split(":", 1)[-1]


def in_gold(num: str, gold: list[str]) -> bool:
    return any(num == g or num.startswith(g + ".") for g in gold)


def check_retrieval(item: dict, ctx) -> dict:
    secs = [sec_num(s["section"]["id"] or "") for s in ctx.sources]
    pages = {p["label"] for s in ctx.sources for p in s["pages"]}
    out = {"parts": [], "missing": []}
    for i, part in enumerate(item.get("parts", []), 1):
        ok = any(in_gold(n, part["gold"]) for n in secs)
        out["parts"].append(ok)
        if not ok:
            out["missing"].append(f"part {i} ({'/'.join(part['gold'])})")
    figs = {f["number"] for f in ctx.figures}
    eqs = {e["number"] for e in ctx.equations}
    ids = {s["chunk_id"] for s in ctx.sources}
    out["missing"] += [f"Fig {f}" for f in item.get("figures", []) if f not in figs]
    out["missing"] += [f"Eq {e}" for e in item.get("equations", []) if e not in eqs]
    out["missing"] += [f"p.{p}" for p in item.get("pages", []) if p not in pages]
    out["missing"] += [c for c in item.get("chunks", []) if c not in ids]
    out["ok"] = not out["missing"] if item.get("expect") != "abstain" else True
    out["sections"] = sorted(set(n for n in secs if n), key=lambda x: [int(p) if p.isdigit() else 0 for p in x.split(".")])
    out["low_confidence"] = ctx.low_confidence
    return out


def check_answer(item: dict, done: dict, n_sources: int) -> dict:
    text = done.get("answer_markdown") or ""
    shown = text or done.get("message", "")
    abstained = bool(done.get("not_in_book"))
    problems: list[str] = []
    # format, on everything the reader sees
    if GROUPED_CITE.search(shown):
        problems.append("grouped citation left raw")
    no_fences = re.sub(r"```.*?```", "", shown, flags=re.S)
    if any("$" in span for span in re.findall(r"`([^`\n]+)`", no_fences)):  # spans paired left to right
        problems.append("raw $math$ inside a code span (shown unrendered)")
    if "NOT_IN_BOOK" in shown.upper().replace(" ", "_"):
        problems.append("NOT_IN_BOOK sentinel leaked")
    if abstained and re.search(r"check yourself", shown, re.I):
        problems.append("quiz on an abstention")
    if abstained and re.search(r"\[S\d+\]|#", done.get("message", "")):
        problems.append("markdown/citations in abstention notice")
    cited = list(dict.fromkeys(re.findall(r"\[S(\d+)\]", text)))
    used = {u.lstrip("S") for u in done.get("used_sources", [])}
    if any(c not in used for c in cited):
        problems.append("cited source missing from bibliography")
    if any(int(c) > n_sources for c in cited):
        problems.append("citation to unknown source")
    fmt_ok = not problems

    content: list[str] = []
    expect = item.get("expect", "answer")
    body = re.sub(r"#{1,6}\s*Check yourself.*", "", text, flags=re.I | re.S)  # don't credit quiz questions
    hedged = bool(NOT_COVERED.search(body))
    if expect == "abstain":
        if not abstained and not (hedged and len(body) < 1500):
            content.append("answered a question the book does not cover")
    elif expect == "partial":
        if abstained:
            content.append("abstained although part is covered")
        elif not hedged:
            content.append("did not say which part is not covered")
    else:
        if abstained:
            content.append("false abstention")
        elif hedged:
            content.append("says part of the question is not covered, but the book covers every part")
    if not abstained:
        for group in item.get("must", []):
            if not any(re.search(rx, body, re.I) for rx in group):
                content.append("missing: " + " | ".join(group)[:60])
    for group in item.get("must_not", []):
        if any(re.search(rx, shown, re.I) for rx in group):
            content.append("forbidden content: " + " | ".join(group)[:60])
    return {"format_ok": fmt_ok, "format_problems": problems, "content_ok": not content, "content_problems": content,
            "abstained": abstained, "hedged": hedged and expect == "answer", "chars": len(text)}


def run_answer(svc, question: str) -> tuple[dict, dict]:
    sources: dict = {}
    done: dict = {}
    for ev in svc.ask_stream(question, "explain"):
        if ev["type"] == "sources":
            sources = ev
        elif ev["type"] == "done":
            done = ev
    return sources, done


def judge(item: dict, done: dict) -> dict:
    from bookrag.llm.gemini import Gemini

    shown = done.get("answer_markdown") or ("[REFUSED] " + done.get("message", ""))
    prompt = (f"QUESTION:\n{item['q']}\n\nEXPECTED BEHAVIOUR: {item.get('expect')}\n"
              f"WHAT A GOOD ANSWER COVERS (from the book):\n" + "\n".join(f"- {p['about']}" for p in item.get("parts", []))
              + f"\n\nANSWER:\n{shown[:12000]}")
    res = Gemini().generate(JUDGE_SYSTEM, prompt, json_schema=JUDGE_SCHEMA, temperature=0.0, max_tokens=600)
    return json.loads(res.text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", type=Path, default=ROOT / "eval" / "aima3_reasoning.json")
    ap.add_argument("--ids", default="", help="comma-separated id prefixes to run (default: all)")
    ap.add_argument("--answers", action="store_true", help="generate answers with Gemini and check them")
    ap.add_argument("--judge", action="store_true", help="also grade each answer with Gemini (more quota)")
    ap.add_argument("--fresh", action="store_true", help="ignore cached answers")
    ap.add_argument("--sleep", type=float, default=3.0, help="seconds between AI calls (free-tier rate limits)")
    ap.add_argument("--show", action="store_true", help="print each answer")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "eval")
    args = ap.parse_args()

    from bookrag.retrieval.retriever import Retriever
    from bookrag.retrieval.store import Library
    from bookrag.service import StudyService

    items = json.loads(args.bank.read_text(encoding="utf-8"))
    if args.ids:
        prefixes = [p.strip() for p in args.ids.split(",") if p.strip()]
        items = [it for it in items if any(it["id"].startswith(p) for p in prefixes)]
    lib = Library()
    svc = StudyService(lib, Retriever(lib))
    if args.fresh:
        svc.cache.get = lambda key: None  # type: ignore[method-assign]

    rows = []
    for n, item in enumerate(items, 1):
        t0 = time.perf_counter()
        from bookrag.retrieval.retriever import Filters

        mode = svc.detect_mode(item["q"])
        ctx = svc.build_context(item["q"], mode, Filters())
        row = {"id": item["id"], "type": item.get("type"), "expect": item.get("expect"),
               "retrieval": check_retrieval(item, ctx), "strategy": ctx.retrieval.get("strategy"),
               "subqueries": ctx.retrieval.get("subqueries"), "n_sources": len(ctx.sources)}
        if args.answers:
            _, done = run_answer(svc, item["q"])
            row["answer"] = check_answer(item, done, len(ctx.sources))
            row["model"] = done.get("model")
            row["output"] = done.get("answer_markdown") or done.get("message", "")
            if done.get("retrieval_only"):
                row["answer"]["content_ok"] = False
                row["answer"]["content_problems"] = ["no AI answer: " + (done.get("message") or "")[:80]]
            if args.judge and not done.get("retrieval_only"):
                time.sleep(args.sleep)
                try:
                    row["judge"] = judge(item, done)
                except Exception as e:  # grading is best-effort
                    row["judge"] = {"score": None, "comment": f"judge failed: {e}"}
            if not done.get("cached"):
                time.sleep(args.sleep)
        row["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        print_row(n, len(items), row, args.show)

    summary(rows, args)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"reasoning-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull report: {path}")
    failed = [r for r in rows if not passed(r)]
    sys.exit(1 if failed else 0)


def passed(r: dict) -> bool:
    ok = r["retrieval"]["ok"]
    if "answer" in r:
        ok = ok and r["answer"]["format_ok"] and r["answer"]["content_ok"]
    return ok


def mark(ok: bool | None) -> str:
    return "  -  " if ok is None else (" PASS" if ok else " FAIL")


def print_row(n: int, total: int, r: dict, show: bool) -> None:
    rt = r["retrieval"]
    a = r.get("answer")
    secs = ",".join(rt["sections"][:7]) + ("…" if len(rt["sections"]) > 7 else "")
    line = f"[{n:2d}/{total}] {r['id'][:30]:30s} retr{mark(rt['ok'])}"
    if a:
        line += f"  answer{mark(a['content_ok'])}  format{mark(a['format_ok'])}"
        if "judge" in r and r["judge"].get("score") is not None:
            line += f"  judge {r['judge']['score']}/5"
    print(line, flush=True)
    print(f"        sections {secs}   ({r['strategy']}, {r['n_sources']} passages, {r['seconds']}s)")
    for m in rt["missing"]:
        print(f"        ! retrieval missing {m}")
    if a:
        for p in a["format_problems"] + a["content_problems"]:
            print(f"        ! {p}")
        if a.get("hedged"):
            print("        ~ answer says something is not covered (check it)")
    if "judge" in r and r["judge"].get("comment"):
        print(f"        judge: {r['judge']['comment'][:200]}")
    if show and "output" in r:
        print("        " + r["output"].replace("\n", "\n        ")[:6000])


def summary(rows: list[dict], args) -> None:
    n = len(rows)
    print("\n" + "=" * 78)
    print(f"{'id':32s} {'expect':8s} {'retrieval':10s} {'answer':8s} {'format':8s} {'judge':5s}")
    print("-" * 78)
    for r in rows:
        a = r.get("answer")
        j = r.get("judge", {}).get("score")
        print(f"{r['id'][:32]:32s} {r['expect']:8s} {mark(r['retrieval']['ok']):10s} "
              f"{mark(a['content_ok']) if a else '  -  ':8s} {mark(a['format_ok']) if a else '  -  ':8s} {j if j else '-'}")
    print("-" * 78)
    retr = sum(r["retrieval"]["ok"] for r in rows)
    parts = [p for r in rows for p in r["retrieval"]["parts"]]
    print(f"Retrieval: {retr}/{n} questions fully covered; {sum(parts)}/{len(parts)} question parts have gold evidence")
    if args.answers:
        ans = [r for r in rows if "answer" in r]
        print(f"Answers:   content {sum(r['answer']['content_ok'] for r in ans)}/{len(ans)}, "
              f"format {sum(r['answer']['format_ok'] for r in ans)}/{len(ans)}, "
              f"false abstentions {sum(1 for r in ans if r['expect'] != 'abstain' and r['answer']['abstained'])}")
        js = [r["judge"]["score"] for r in rows if r.get("judge", {}).get("score")]
        if js:
            print(f"Judge:     mean {sum(js) / len(js):.2f}/5 over {len(js)}")
    print(f"PASSED {sum(passed(r) for r in rows)}/{n}")


if __name__ == "__main__":
    main()
