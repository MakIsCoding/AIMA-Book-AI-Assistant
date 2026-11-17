import json
from pathlib import Path

import bm25s
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from step03_build_index import normalize_aima_text


class AIMARetriever:
    def __init__(
        self,
        chunks_path: str = "data/processed/chunks.jsonl",
        parents_path: str = "data/processed/parents.json",
        index_dir: str = "data/index",
        embed_model_name: str = "BAAI/bge-m3",
        reranker_model_name: str = "BAAI/bge-reranker-v2-m3",
        load_dense: bool = True,
    ):
        self.chunks = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line))

        with open(parents_path, "r", encoding="utf-8") as f:
            self.parents = json.load(f)

        idx_path = Path(index_dir)
        self.bm25 = bm25s.BM25.load(str(idx_path / "bm25s_store"))
        self.load_dense = load_dense
        self.dense_matrix = None
        self.embedder = None
        self.reranker = None

        if load_dense:
            dense_path = idx_path / "dense_embeddings.npy"
            if not dense_path.exists():
                raise FileNotFoundError(f"Dense embeddings not found at {dense_path}. Run step03_build_index.py first.")
            self.dense_matrix = np.load(dense_path)
            if len(self.chunks) != self.dense_matrix.shape[0]:
                raise ValueError(
                    f"Index mismatch: {len(self.chunks)} chunks in {chunks_path} "
                    f"does not match dense matrix shape {self.dense_matrix.shape} in {index_dir}. "
                    "Please run step03_build_index.py to rebuild the index."
                )
            self.embedder = SentenceTransformer(embed_model_name)
            self.reranker = CrossEncoder(reranker_model_name, max_length=512)

        self.core_mask = np.array([c["section_type"] == "core_text" for c in self.chunks], dtype=bool)

    def search(
        self,
        query: str,
        pool_size: int = 50,
        final_k: int = 6,
        rrf_k: int = 60,
        include_notes_and_exercises: bool = False,
        mode: str = "hybrid_rerank",
    ) -> dict:
        valid_indices = set(range(len(self.chunks))) if include_notes_and_exercises else set(np.where(self.core_mask)[0])

        q_norm = normalize_aima_text(query)
        q_tokens = bm25s.tokenize([q_norm], stopwords="en", stemmer=None)
        raw_bm25_k = min(len(self.chunks), pool_size * 3)
        bm25_ids, _ = self.bm25.retrieve(q_tokens, k=raw_bm25_k)
        bm25_ranked = [int(idx) for idx in bm25_ids[0] if int(idx) in valid_indices][:pool_size]

        if mode == "bm25":
            fused_pool = bm25_ranked
            selected_ids = fused_pool[:final_k]
        else:
            if not self.load_dense or self.dense_matrix is None:
                raise RuntimeError("Dense search requested but dense models were not loaded.")
            q_vec = self.embedder.encode([query], normalize_embeddings=True)[0].astype(np.float32)
            dense_scores = np.dot(self.dense_matrix, q_vec)
            if not include_notes_and_exercises:
                dense_scores = np.where(self.core_mask, dense_scores, -1e9)
            dense_ranked = [int(idx) for idx in np.argsort(dense_scores)[::-1][:pool_size]]

            if mode == "dense":
                fused_pool = dense_ranked
                selected_ids = fused_pool[:final_k]
            else:
                rrf_scores = {}
                for rank, idx in enumerate(bm25_ranked, start=1):
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
                for rank, idx in enumerate(dense_ranked, start=1):
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

                fused_pool = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:pool_size]

                if mode == "hybrid_rrf":
                    selected_ids = fused_pool[:final_k]
                else:
                    pairs = [[query, self.chunks[idx]["contextualized_text"]] for idx in fused_pool]
                    ce_scores = self.reranker.predict(pairs, batch_size=32, show_progress_bar=False)
                    reranked_order = np.argsort(ce_scores)[::-1][:final_k]
                    selected_ids = [fused_pool[i] for i in reranked_order]

        top_chunks = [self.chunks[idx] for idx in selected_ids]
        pool_chunks = [self.chunks[idx] for idx in fused_pool]

        expanded_parents = []
        seen_parent_ids = set()
        for ch in top_chunks:
            pid = ch["parent_id"]
            if pid not in seen_parent_ids:
                seen_parent_ids.add(pid)
                parent_obj = self.parents[pid].copy()
                parent_obj["matched_child_snippet"] = ch["raw_text"]
                expanded_parents.append(parent_obj)

        return {
            "query": query,
            "pool_chunks": pool_chunks,
            "top_chunks": top_chunks,
            "parent_contexts": expanded_parents,
        }
