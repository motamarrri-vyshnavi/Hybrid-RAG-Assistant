
"""Hybrid retrieval: dense (Gemini embeddings + FAISS) + sparse (BM25), fused with RRF or weighted scores."""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .store import Chunk, VectorStore

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"\w+", re.UNICODE)

_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for",
    "with", "is", "are", "was", "were", "be", "been", "it", "this",
    "that", "these", "those", "as", "at", "by", "from", "what",
    "which", "who", "how", "do", "does", "did", "i", "you", "we",
    "they", "he", "she",
}


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase tokens and remove common stop words."""
    if not text or not text.strip():
        return []

    return [
        token
        for token in _TOKEN.findall(text.lower())
        if token not in _STOP
    ]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None

    def to_dict(self, idx: int) -> dict:
        return {
            "n": idx,
            "source": self.chunk.doc_name,
            "page": self.chunk.page,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
        }


class HybridRetriever:

    def __init__(
        self,
        store: VectorStore,
        client,
        settings: Settings,
    ):
        self.store = store
        self.client = client
        self.s = settings

        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: list[int] = []
        self._sig: Optional[tuple[int, int]] = None

        self._lock = threading.Lock()

    # ---------------------------------------------------------
    # BM25 index management
    # ---------------------------------------------------------

    def _ensure_bm25(self) -> None:

        with self._lock:
            sig = self.store.signature()

            if sig == self._sig:
                return

            rows = self.store.all_texts()

            self._bm25_ids = [row[0] for row in rows]

            self._bm25 = (
                BM25Okapi([tokenize(text) or ["_"] for _, text in rows])
                if rows else None
            )

            self._sig = sig

    def _sparse(self, query: str, k: int) -> list[tuple[int, float]]:

        self._ensure_bm25()

        tokens = tokenize(query)

        if self._bm25 is None or not tokens:
            return []

        scores = self._bm25.get_scores(tokens)

        order = np.argsort(-scores)[:k]

        return [
            (self._bm25_ids[i], float(scores[i]))
            for i in order
            if np.isfinite(scores[i])
        ]

    # ---------------------------------------------------------
    # Dense retrieval
    # ---------------------------------------------------------

    def _dense(self, query: str, k: int) -> list[tuple[int, float]]:

        if self.store.stats()["vectors"] == 0:
            return []

        qvec = self.client.embed(
            [query],
            "RETRIEVAL_QUERY",
        )[0]

        if not np.all(np.isfinite(qvec)):
            raise ValueError("Query embedding contains invalid values")

        return self.store.search(qvec, k)

    # ---------------------------------------------------------
    # Public retrieval method
    # ---------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        fusion: Optional[str] = None,
    ) -> list[Hit]:

        # 1. Validate query
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        # 2. Resolve default settings
        top_k = self.s.top_k if top_k is None else top_k
        alpha = self.s.alpha if alpha is None else alpha
        fusion = self.s.fusion if fusion is None else fusion

        # 3. Validate retrieval settings
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if not isinstance(alpha, (int, float)) or not np.isfinite(alpha):
            raise ValueError("alpha must be a finite number")

        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        if fusion not in ("rrf", "weighted"):
            raise ValueError("fusion must be 'rrf' or 'weighted'")

        # 4. Determine number of candidates
        fetch_k = max(
            top_k * self.s.candidate_multiplier,
            20,
        )

        # 5. Retrieve from dense and sparse methods
        dense = self._dense(query, fetch_k) if alpha > 0 else []
        sparse = self._sparse(query, fetch_k) if alpha < 1 else []

        # 6. Create rankings and score dictionaries
        d_rank = {
            cid: rank
            for rank, (cid, _) in enumerate(dense, 1)
        }

        s_rank = {
            cid: rank
            for rank, (cid, _) in enumerate(sparse, 1)
        }

        d_score = dict(dense)
        s_score = dict(sparse)

        candidates = set(d_rank) | set(s_rank)

        if not candidates:
            return []

        fused: dict[int, float] = {}

        # 7. Weighted score fusion
        if fusion == "weighted":

            def normalize(scores: dict[int, float]) -> dict[int, float]:

                if not scores:
                    return {}

                values = np.array(list(scores.values()), dtype=float)

                if not np.all(np.isfinite(values)):
                    raise ValueError("Retrieval scores contain invalid values")

                low = float(np.min(values))
                high = float(np.max(values))

                if high == low:
                    return {key: 1.0 for key in scores}

                return {
                    key: (value - low) / (high - low)
                    for key, value in scores.items()
                }

            dense_normalized = normalize(d_score)
            sparse_normalized = normalize(s_score)

            for cid in candidates:
                fused[cid] = (
                    alpha * dense_normalized.get(cid, 0.0)
                    + (1 - alpha) * sparse_normalized.get(cid, 0.0)
                )

        # 8. Reciprocal Rank Fusion
        else:

            k_rrf = self.s.rrf_k

            if k_rrf <= 0:
                raise ValueError("rrf_k must be greater than 0")

            for cid in candidates:
                fused[cid] = (
                    alpha * (
                        1 / (k_rrf + d_rank[cid])
                        if cid in d_rank else 0.0
                    )
                    + (1 - alpha) * (
                        1 / (k_rrf + s_rank[cid])
                        if cid in s_rank else 0.0
                    )
                )

        # 9. Sort and select top results
        top = sorted(
            fused.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        # 10. Retrieve corresponding chunks
        chunks = self.store.get_chunks(
            [cid for cid, _ in top]
        )

        return [
            Hit(
                chunk=chunks[cid],
                score=score,
                dense_score=d_score.get(cid),
                dense_rank=d_rank.get(cid),
                bm25_score=s_score.get(cid),
                bm25_rank=s_rank.get(cid),
            )
            for cid, score in top
            if cid in chunks
        ]
