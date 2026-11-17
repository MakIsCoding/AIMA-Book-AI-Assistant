"""Build the BM25 and dense indexes for one ingested book directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..config import settings
from .tokenize import structural_tokens, tokenize


def load_chunks(book_dir: Path) -> list[dict]:
    with open(book_dir / "chunks.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def short_header(chunk: dict) -> str:
    """Location label for embeddings: chapter and section path, without page/ordinal noise."""
    parts = [p.strip() for p in chunk["header"].split(" | ")]
    keep = [p for p in parts[1:] if not p.startswith(("p. ", "pp. ", "part ", "Part ")) and p not in
            ("Exercise", "Figure/Algorithm", "Section overview", "Equation")]
    return " > ".join(keep)


def bm25_text(chunk: dict) -> str:
    terms = ", ".join(chunk.get("key_terms", []))
    return f"{chunk['header']}\n{('Key terms: ' + terms) if terms else ''}\n{chunk['text']}"


def dense_text(chunk: dict) -> str:
    terms = ", ".join(chunk.get("key_terms", []))
    lead = short_header(chunk)
    if chunk["kind"] == "exercise":
        lead += " > Exercise"
    return f"{lead}\n{('Key terms: ' + terms) if terms else ''}\n{chunk['text']}".strip()


def chunks_fingerprint(chunks: list[dict]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c["chunk_id"].encode())
        h.update(str(len(c["text"])).encode())
    return h.hexdigest()[:16]


def text_hash(text: str) -> str:
    return hashlib.sha1(f"{settings.embed_model}\n{text}".encode("utf-8")).hexdigest()


def load_previous_vectors(index_dir: Path) -> dict[str, np.ndarray]:
    """hash -> embedding from the previous build (empty if missing or built with another model)."""
    try:
        meta = json.loads((index_dir / "hashes.json").read_text(encoding="utf-8"))
        if meta.get("embed_model") != settings.embed_model:
            return {}
        mat = np.load(index_dir / "dense.npy").astype(np.float32)
        if len(meta["hashes"]) != mat.shape[0]:
            return {}
        return dict(zip(meta["hashes"], mat))
    except Exception:
        return {}


def build_index(book_dir: Path, batch_size: int = 16, log=print) -> None:
    import bm25s

    book_dir = Path(book_dir)
    chunks = load_chunks(book_dir)
    out = book_dir / "index"
    out.mkdir(exist_ok=True)
    t0 = time.time()

    corpus = [tokenize(bm25_text(c)) + structural_tokens(c) for c in chunks]
    retriever = bm25s.BM25(k1=1.2, b=0.75)
    retriever.index(corpus, show_progress=False)
    retriever.save(str(out / "bm25"))
    log(f"[bm25] {len(chunks)} docs, vocab {len(retriever.vocab_dict)} ({time.time() - t0:.1f}s)")

    from sentence_transformers import SentenceTransformer

    device = settings.resolve_device()
    model = SentenceTransformer(settings.embed_model, device=device)
    if device == "cuda" and settings.fp16:
        model.half()
    model.max_seq_length = 512
    texts = [dense_text(c) for c in chunks]
    hashes = [text_hash(t) for t in texts]
    vecs = np.zeros((len(texts), model.get_sentence_embedding_dimension()), dtype=np.float32)
    # Reuse embeddings of chunks whose text did not change since the last build.
    previous = load_previous_vectors(out)
    todo = []
    for i, h in enumerate(hashes):
        if h in previous:
            vecs[i] = previous[h]
        else:
            todo.append(i)
    log(f"[dense] reusing {len(texts) - len(todo)} unchanged embeddings, encoding {len(todo)} new/changed chunks")
    order = sorted(todo, key=lambda j: len(texts[j]))  # length-sorted batches waste less padding
    t1 = time.time()
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        emb = model.encode([texts[j] for j in idx], normalize_embeddings=True, batch_size=batch_size,
                           show_progress_bar=False, convert_to_numpy=True)
        vecs[idx] = emb
        if (i // batch_size) % 40 == 0:
            log(f"[dense] {min(i + batch_size, len(order))}/{len(order)}")
    np.save(out / "dense.npy", vecs.astype(np.float16))
    (out / "hashes.json").write_text(json.dumps({"embed_model": settings.embed_model, "hashes": hashes}), encoding="utf-8")
    meta = {
        "embed_model": settings.embed_model,
        "dim": int(vecs.shape[1]),
        "count": len(chunks),
        "fingerprint": chunks_fingerprint(chunks),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tokenizer": "bookrag.index.tokenize v1",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"[dense] {vecs.shape} on {device} ({time.time() - t1:.1f}s). Index ready at {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build BM25 + dense indexes for an ingested book.")
    ap.add_argument("book_id")
    args = ap.parse_args()
    build_index(settings.data_dir / args.book_id)


if __name__ == "__main__":
    main()
