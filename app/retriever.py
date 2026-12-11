"""Hybrid semantic + keyword retrieval with reciprocal-rank fusion."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.config import get_settings

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:['-][a-zA-Z0-9]+)*")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "what", "when", "where", "which", "who", "why", "with",
}


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


class HybridRetriever:
    def __init__(self, index_dir: Path | None = None) -> None:
        settings = get_settings()
        self.index_dir = index_dir or settings.index_dir
        chunks_path = self.index_dir / "chunks.json"
        vectors_path = self.index_dir / "embeddings.npy"
        manifest_path = self.index_dir / "manifest.json"
        if not chunks_path.exists() or not vectors_path.exists() or not manifest_path.exists():
            raise FileNotFoundError(
                "The document index is missing. Build it first with `python -m app.ingest`."
            )
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.embeddings = np.load(vectors_path, mmap_mode="r")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("embedding_model") != settings.embedding_model:
            raise ValueError("EMBEDDING_MODEL differs from the model used to build this index.")
        if len(self.chunks) != len(self.embeddings):
            raise ValueError("The index metadata and embedding vectors have different lengths.")

        self.bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in self.chunks])
        self.model = SentenceTransformer(
            settings.embedding_model,
            local_files_only=settings.local_embeddings_only,
        )

    def search(self, query: str, limit: int | None = None) -> tuple[list[dict], float, float]:
        settings = get_settings()
        limit = limit or settings.retrieval_candidates
        query_tokens = tokenize(query)
        if not query_tokens:
            return [], 0.0, 0.0

        query_vector = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        semantic_scores = np.asarray(self.embeddings @ query_vector, dtype=np.float32)
        semantic_ids = np.argsort(semantic_scores)[::-1][:limit]
        keyword_scores = self.bm25.get_scores(query_tokens)
        keyword_ids = np.argsort(keyword_scores)[::-1][:limit]

        # Reciprocal Rank Fusion combines rankings without mixing incompatible score scales.
        fused: dict[int, float] = {}
        for ranking in (semantic_ids, keyword_ids):
            for rank, chunk_id in enumerate(ranking, start=1):
                fused[int(chunk_id)] = fused.get(int(chunk_id), 0.0) + 1.0 / (
                    settings.rrf_k + rank
                )
        ordered = sorted(fused, key=fused.get, reverse=True)[:limit]

        content_terms = {token for token in query_tokens if token not in STOP_WORDS}
        results = []
        for chunk_id in ordered:
            chunk_terms = set(tokenize(self.chunks[chunk_id]["text"]))
            overlap = (
                len(content_terms & chunk_terms) / len(content_terms) if content_terms else 0.0
            )
            result = dict(self.chunks[chunk_id])
            result["semantic_score"] = float(semantic_scores[chunk_id])
            result["keyword_score"] = float(keyword_scores[chunk_id])
            result["query_overlap"] = overlap
            result["rrf_score"] = float(fused[chunk_id])
            results.append(result)

        best_semantic = max((item["semantic_score"] for item in results), default=0.0)
        best_overlap = max((item["query_overlap"] for item in results), default=0.0)
        return results, best_semantic, best_overlap
