import json
import re
from pathlib import Path

import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer

AIMA_SYMBOL_PATTERNS = [
    (r"\bida\s*\*", " idastar "),
    (r"\bsma\s*\*", " smastar "),
    (r"\bao\s*\*", " aostar "),
    (r"\ba\s*\*", " astar "),
    (r"\u03b1\s*[-\u2013\u2014]\s*\u03b2", " alphabeta "),
    (r"\balpha\s*[-\u2013\u2014]\s*beta\b", " alphabeta "),
    (r"\btd\s*\(\s*\u03bb\s*\)", " tdlambda "),
    (r"\btd\s*\(\s*lambda\s*\)", " tdlambda "),
    (r"\btd\s*\(\s*0\s*\)", " tdzero "),
    (r"\bq\s*[-\u2013\u2014]\s*learning\b", " qlearning "),
    (r"\bq\s*[-\u2013\u2014]\s*value\b", " qvalue "),
    (r"\bk\s*[-\u2013\u2014]\s*nn\b", " knearest "),
    (r"\bk\s*[-\u2013\u2014]\s*nearest\b", " knearest "),
    (r"\bk\s*[-\u2013\u2014]\s*means\b", " kmeans "),
    (r"\bn\s*[-\u2013\u2014]\s*queens\b", " nqueens "),
    (r"\b8\s*[-\u2013\u2014]\s*queens\b", " eightqueens "),
    (r"\b8\s*[-\u2013\u2014]\s*puzzle\b", " eightpuzzle "),
    (r"\b15\s*[-\u2013\u2014]\s*puzzle\b", " fifteenpuzzle "),
    (r"\bd\s*[-\u2013\u2014]\s*separation\b", " dseparation "),
    (r"\bbelief\s*[-\u2013\u2014]\s*state\b", " beliefstate "),
    (r"\barc\s*[-\u2013\u2014]\s*consistency\b", " arcconsistency "),
    (r"\bac\s*[-\u2013\u2014]\s*3\b", " ac3_algorithm "),
    (r"\bpc\s*[-\u2013\u2014]\s*2\b", " pc2_algorithm "),
    (r"\bl\s*1\b|\bl_1\b", " l1norm "),
    (r"\bl\s*2\b|\bl_2\b", " l2norm "),
    (r"\bnp\s*[-\u2013\u2014]\s*hard\b", " nphard "),
    (r"\bnp\s*[-\u2013\u2014]\s*complete\b", " npcomplete "),
    (r"\btf\s*[-\u2013\u2014]\s*idf\b", " tfidf "),
]

COMPILED_PATTERNS = [(re.compile(pat, re.IGNORECASE), repl) for pat, repl in AIMA_SYMBOL_PATTERNS]


def normalize_aima_text(text: str) -> str:
    norm = text.lower()
    for regex, repl in COMPILED_PATTERNS:
        norm = regex.sub(repl, norm)
    return norm


def build_hybrid_index(
    chunks_path: str = "data/processed/chunks.jsonl",
    index_dir: str = "data/index",
    embed_model_name: str = "BAAI/bge-m3",
    batch_size: int = 32,
):
    import os
    import torch
    num_threads = os.cpu_count() or 8
    torch.set_num_threads(num_threads)

    idx_path = Path(index_dir)
    idx_path.mkdir(parents=True, exist_ok=True)

    chunks = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    total_chunks = len(chunks)
    print(f"Loaded {total_chunks} total chunks. Building BM25s index...")
    normalized_texts = [normalize_aima_text(c["contextualized_text"]) for c in chunks]
    corpus_tokens = bm25s.tokenize(normalized_texts, stopwords="en", stemmer=None)

    bm25_retriever = bm25s.BM25(k1=1.2, b=0.75)
    bm25_retriever.index(corpus_tokens)
    bm25_retriever.save(str(idx_path / "bm25s_store"))

    print(f"Loading {embed_model_name} with {num_threads} CPU threads (max_seq_length=512)...")
    embedder = SentenceTransformer(embed_model_name)
    embedder.max_seq_length = 512

    checkpoint_file = idx_path / "dense_embeddings_checkpoint.npy"
    final_file = idx_path / "dense_embeddings.npy"

    vectors = []
    start_idx = 0
    if checkpoint_file.exists():
        try:
            cached_vectors = np.load(checkpoint_file)
            if cached_vectors.ndim == 2 and cached_vectors.shape[0] < total_chunks:
                start_idx = cached_vectors.shape[0]
                vectors = [cached_vectors]
                print(f"[RESUME] Resuming dense encoding from chunk {start_idx}/{total_chunks}...")
        except Exception as e:
            print(f"[WARNING] Could not read checkpoint, starting from 0: {e}")

    texts_to_encode = [c["contextualized_text"] for c in chunks]
    for b_start in range(start_idx, total_chunks, batch_size):
        b_end = min(b_start + batch_size, total_chunks)
        batch_texts = texts_to_encode[b_start:b_end]
        batch_vecs = embedder.encode(
            batch_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        vectors.append(batch_vecs)

        current_matrix = np.vstack(vectors)
        # Checkpoint every 5 batches or on the final batch
        if (b_end == total_chunks) or ((b_end // batch_size) % 5 == 0):
            np.save(checkpoint_file, current_matrix)
            print(f"Encoded and checkpointed {current_matrix.shape[0]}/{total_chunks} chunks...")

    dense_matrix = np.vstack(vectors)
    np.save(final_file, dense_matrix)
    if checkpoint_file.exists():
        checkpoint_file.unlink()

    print(f"\n[DONE] Saved BM25s store and dense matrix {dense_matrix.shape} to {idx_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build BM25s and dense embeddings index.")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl", help="Path to chunks.jsonl")
    parser.add_argument("--index-dir", default="data/index", help="Output directory for index")
    parser.add_argument("--model", default="BAAI/bge-m3", help="Embedding model name")
    args = parser.parse_args()

    build_hybrid_index(
        chunks_path=args.chunks,
        index_dir=args.index_dir,
        embed_model_name=args.model,
    )
