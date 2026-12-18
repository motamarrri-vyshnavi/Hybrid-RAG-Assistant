"""Offline smoke tests (no API key needed): uses a deterministic fake embedder.
Run:  python tests/test_offline.py     (or: pytest tests)"""
import hashlib
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import SemanticChunker  # noqa: E402
from rag.config import Settings  # noqa: E402
from rag.pipeline import IngestionPipeline, RAGPipeline  # noqa: E402
from rag.store import VectorStore  # noqa: E402

DIM = 128


class FakeClient:
    """Hashed bag-of-words embeddings: similar vocab -> similar vectors."""
    dim = DIM

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT", progress=None):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n

    def generate(self, prompt, system=None, temperature=0.0):
        return "fake"

    def generate_stream(self, prompt, system=None, temperature=0.2):
        yield "fake answer [1]"


def make_settings(tmp: Path) -> Settings:
    return replace(Settings.from_env(), data_dir=tmp, embed_dim=DIM, min_chunk_chars=100, max_chunk_chars=600)


def test_chunker_splits_on_topic_shift():
    cats = " ".join(["Cats purr and meow. Kittens chase yarn and cats sleep. A cat grooms its fur."] * 3)
    cars = " ".join(["Engines burn fuel. Cars need tyres and fuel. A car engine has pistons."] * 3)
    ch = SemanticChunker(FakeClient().embed, breakpoint_percentile=85, min_chunk_chars=50, max_chunk_chars=2000, overlap_sentences=0)
    chunks = ch.split(cats + " " + cars)
    assert len(chunks) >= 2, chunks
    assert all(len(c) <= 2000 for c in chunks)


def test_end_to_end_persistence_and_hybrid():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        client = FakeClient()
        store = VectorStore(s.index_dir, DIM)
        ing = IngestionPipeline(store, client, s)

        res = ing.ingest_path(Path(__file__).resolve().parent.parent / "data/sample/rag_overview.md", progress=lambda *_: None)
        assert res.status == "ingested" and res.n_chunks >= 2
        assert ing.ingest_path(Path(__file__).resolve().parent.parent / "data/sample/rag_overview.md").status == "skipped"

        # --- persistence: brand-new store object reads the same data from disk
        n = store.stats()["chunks"]
        store2 = VectorStore(s.index_dir, DIM)
        assert store2.stats() == store.stats() and store2.index.ntotal == n

        # --- auto-rebuild when the FAISS file is lost
        store2.index_path.unlink()
        store3 = VectorStore(s.index_dir, DIM)
        assert store3.index.ntotal == n

        # --- hybrid retrieval
        rag = RAGPipeline(store3, client, s)
        hits = rag.retrieve("Reciprocal Rank Fusion", top_k=3)
        assert hits and any("Reciprocal Rank Fusion" in h.chunk.text for h in hits)
        assert any(h.bm25_rank for h in hits) and any(h.dense_rank for h in hits)
        for fusion in ("rrf", "weighted"):
            for alpha in (0.0, 0.5, 1.0):
                assert rag.retrieve("FAISS index on disk", top_k=3, alpha=alpha, fusion=fusion)
        assert "".join(rag.stream_answer("q", hits)).startswith("fake")

        # --- delete
        assert store3.delete_document("rag_overview.md")
        assert store3.stats()["chunks"] == 0 and store3.index.ntotal == 0
        assert rag.retrieve("anything") == []


if __name__ == "__main__":
    test_chunker_splits_on_topic_shift()
    test_end_to_end_persistence_and_hybrid()
    print("All offline tests passed ✅")
