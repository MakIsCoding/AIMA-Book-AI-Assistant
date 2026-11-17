"""Retrieval evaluation: Hit@k / MRR / Recall@pool per retrieval mode.

python -m bookrag.evaluate eval/aima3_retrieval.json [--modes bm25,dense,hybrid,rerank]

Gold labels are section numbers; a hit counts when the chunk's section equals a gold
section or lies inside it (gold "15.2" accepts 15.2.1, 15.2.2, ...).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .index.tokenize import tokenize
from .retrieval.retriever import Filters, Retriever
from .retrieval.store import Library


def is_gold(section_id: str, gold: list[str]) -> bool:
    num = section_id.split(":", 1)[-1]
    return any(num == g or num.startswith(g + ".") for g in gold)


def ranked(ret: Retriever, q: str, mode: str, k: int) -> list[dict]:
    if mode == "rerank":
        return [h.chunk for h in ret.search(q, k=k, max_per_section=k)["hits"]]
    if mode == "hybrid":
        return [h.chunk for h in ret.search(q, k=k, rerank=False, max_per_section=k)["hits"]]
    if mode == "bm25":
        scores = np.zeros(len(ret.chunks), dtype=np.float32)
        for bid, sl in ret.book_slices.items():
            scores[sl] = ret.bm25[bid].get_scores(tokenize(q))
        return [ret.chunks[i] for i in np.argsort(-scores)[:k]]
    if mode == "dense":
        s = ret.dense @ ret.embed([q])[0]
        return [ret.chunks[i] for i in np.argsort(-s)[:k]]
    raise ValueError(mode)


def run(path: Path, modes: list[str], k: int = 5) -> dict:
    items = json.loads(path.read_text(encoding="utf-8"))
    ret = Retriever(Library())
    report = {}
    for mode in modes:
        hit = mrr = recall_pool = 0.0
        fails = []
        for it in items:
            top = ranked(ret, it["q"], mode, 40)
            rank = next((r for r, c in enumerate(top[:k], 1) if is_gold(c["section_id"], it["gold"])), None)
            if rank:
                hit += 1
                mrr += 1 / rank
            else:
                fails.append({"q": it["q"], "gold": it["gold"], "got": [c["section_id"].split(":")[-1] for c in top[:3]]})
            recall_pool += any(is_gold(c["section_id"], it["gold"]) for c in top)
        n = len(items)
        report[mode] = {"hit@k": round(hit / n, 3), "mrr@k": round(mrr / n, 3), "recall@40": round(recall_pool / n, 3), "fails": fails}
        print(f"{mode:7s} Hit@{k} {hit / n:.3f}  MRR@{k} {mrr / n:.3f}  Recall@40 {recall_pool / n:.3f}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_file", type=Path)
    ap.add_argument("--modes", default="bm25,dense,hybrid,rerank")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--show-fails", action="store_true")
    args = ap.parse_args()
    rep = run(args.eval_file, args.modes.split(","), args.k)
    if args.show_fails:
        for mode, r in rep.items():
            for f in r["fails"]:
                print(f"[{mode}] {f['q'][:70]} | gold {f['gold']} | got {f['got']}")


if __name__ == "__main__":
    main()
