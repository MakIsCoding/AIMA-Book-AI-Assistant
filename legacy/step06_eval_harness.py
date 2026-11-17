import json

from step04_retriever import AIMARetriever


def is_gold_match(chunk_breadcrumb: str, gold_target: str) -> bool:
    return gold_target.lower() in chunk_breadcrumb.lower()


def run_evaluation(
    retriever: AIMARetriever,
    eval_file: str = "data/eval_questions.json",
    mode: str = "hybrid_rerank",
):
    with open(eval_file, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    recall_50_hits = 0
    hit_5_hits = 0
    mrr_5_sum = 0.0
    failed_queries = []

    for item in eval_items:
        q = item["question"]
        gold_sub = item["gold_breadcrumb_substring"]

        res = retriever.search(q, pool_size=50, final_k=5, mode=mode)

        in_pool = any(is_gold_match(c["breadcrumb"], gold_sub) for c in res["pool_chunks"])
        if in_pool:
            recall_50_hits += 1

        rank_found = None
        for rank, c in enumerate(res["top_chunks"][:5], start=1):
            if is_gold_match(c["breadcrumb"], gold_sub):
                rank_found = rank
                break

        if rank_found is not None:
            hit_5_hits += 1
            mrr_5_sum += 1.0 / rank_found
        else:
            failed_queries.append({
                "question": q,
                "expected": gold_sub,
                "in_top_50_pool": in_pool,
                "top_3_returned": [c["breadcrumb"] for c in res["top_chunks"][:3]],
            })

    n = len(eval_items)
    recall_50 = recall_50_hits / n
    hit_5 = hit_5_hits / n
    mrr_5 = mrr_5_sum / n

    print(f"\n=== EVAL RESULTS (mode: {mode} | N={n}) ===")
    print(f"Recall@50 : {recall_50:.3f} (Target >= 0.95)")
    print(f"Hit@5     : {hit_5:.3f} (Target >= 0.85)")
    print(f"MRR@5     : {mrr_5:.3f}")

    if failed_queries:
        print(f"\n--- FAILED QUERIES ({len(failed_queries)}) ---")
        for fq in failed_queries[:10]:
            stage_blame = "RERANKER LOST IT" if fq["in_top_50_pool"] else "RETRIEVER/TOKENIZER MISSED IT"
            print(f"[{stage_blame}] Q: {fq['question']}")
            print(f"   Expected : {fq['expected']}")
            print(f"   Got Top 3: {fq['top_3_returned']}")

    return {"recall_50": recall_50, "hit_5": hit_5, "mrr_5": mrr_5}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate AIMA retriever on benchmark queries.")
    parser.add_argument("--eval-file", default="data/eval_questions.json", help="Path to evaluation questions JSON")
    parser.add_argument("--mode", default="all", choices=["all", "bm25", "dense", "hybrid_rrf", "hybrid_rerank"], help="Retrieval mode")
    args = parser.parse_args()

    load_dense = (args.mode != "bm25")
    ret = AIMARetriever(load_dense=load_dense)
    modes = ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"] if args.mode == "all" else [args.mode]
    for m in modes:
        run_evaluation(ret, eval_file=args.eval_file, mode=m)
