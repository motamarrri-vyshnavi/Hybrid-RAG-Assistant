
"""
Offline smoke tests for the RAG project.

No Gemini API key required.
Uses a deterministic fake embedding client.

Run:
    python -m pytest tests/test_offline.py -v
"""

import hashlib
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.chunking import FixedChunker
from rag.config import Settings
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.store import VectorStore


DIM = 128


class FakeClient:

    dim = DIM

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT", progress=None):
        out = np.zeros((len(texts), DIM), dtype=np.float32)

        for i, text in enumerate(texts):
            words = re.findall(r"\w+", text.lower())

            for word in words:
                index = (
                    int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM
                )
                out[i, index] += 1

        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1

        return out / norms

    def generate(self, prompt, system=None, temperature=0.0):
        return "fake"

    def generate_stream(self, prompt, system=None, temperature=0.2):
        yield "fake answer [1]"


def make_settings(tmp: Path) -> Settings:
    return replace(
        Settings.from_env(),
        data_dir=tmp,
        embed_dim=DIM
    )


# --------------------------------------------------
# TEST 1: Fixed Chunking
# --------------------------------------------------

def test_fixed_chunker_splits_text():

    text = " ".join(
        ["Python is a programming language. Django is a Python framework."] * 30
    )

    chunker = FixedChunker(
        chunk_size=200,
        chunk_overlap=20
    )

    chunks = chunker.split(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert all(chunk.strip() for chunk in chunks)


# --------------------------------------------------
# TEST 2: End-to-End Ingestion and Retrieval
# --------------------------------------------------

def test_end_to_end_persistence_and_hybrid():

    sample_file = (
        PROJECT_ROOT / "data" / "sample" / "rag_overview.md"
    )

    assert sample_file.exists(), f"Sample file not found: {sample_file}"

    with tempfile.TemporaryDirectory() as directory:

        settings = make_settings(Path(directory))
        client = FakeClient()

        stores = []

        try:
            # --------------------------------------
            # Initial ingestion
            # --------------------------------------

            store = VectorStore(settings.index_dir, DIM)
            stores.append(store)

            ingestion = IngestionPipeline(
                store,
                client,
                settings
            )

            result = ingestion.ingest_path(
                sample_file,
                progress=lambda *_: None
            )

            assert result.status == "ingested"
            assert result.n_chunks >= 2

            # Duplicate ingestion
            duplicate = ingestion.ingest_path(sample_file)
            assert duplicate.status == "skipped"

            number_of_chunks = store.stats()["chunks"]

            # --------------------------------------
            # Persistence test
            # --------------------------------------

            store.close()

            store2 = VectorStore(settings.index_dir, DIM)
            stores.append(store2)

            assert store2.stats()["chunks"] == number_of_chunks
            assert store2.index.ntotal == number_of_chunks

            # --------------------------------------
            # FAISS rebuilding test
            # --------------------------------------

            store2.close()
            store2.index_path.unlink()

            store3 = VectorStore(settings.index_dir, DIM)
            stores.append(store3)

            assert store3.index.ntotal == number_of_chunks

            # --------------------------------------
            # Hybrid retrieval test
            # --------------------------------------

            rag = RAGPipeline(
                store3,
                client,
                settings
            )

            hits = rag.retrieve(
                "Reciprocal Rank Fusion",
                top_k=3
            )

            assert hits

            assert any(
                "Reciprocal Rank Fusion" in hit.chunk.text
                for hit in hits
            )

            assert any(hit.bm25_rank for hit in hits)
            assert any(hit.dense_rank for hit in hits)

            # --------------------------------------
            # Fusion strategy tests
            # --------------------------------------

            for fusion in ("rrf", "weighted"):
                for alpha in (0.0, 0.5, 1.0):

                    results = rag.retrieve(
                        "FAISS index on disk",
                        top_k=3,
                        alpha=alpha,
                        fusion=fusion
                    )

                    assert results

            # --------------------------------------
            # Streaming answer test
            # --------------------------------------

            answer = "".join(
                rag.stream_answer("q", hits)
            )

            assert answer.startswith("fake")

            # --------------------------------------
            # Document deletion test
            # --------------------------------------

            deleted = store3.delete_document("rag_overview.md")

            assert deleted
            assert store3.stats()["chunks"] == 0
            assert store3.index.ntotal == 0

            assert rag.retrieve("anything") == []

        finally:
            # IMPORTANT:
            # Close all SQLite connections BEFORE
            # TemporaryDirectory tries to delete its files.

            for current_store in reversed(stores):
                current_store.close()


# --------------------------------------------------
# Run tests directly
# --------------------------------------------------

if __name__ == "__main__":

    test_fixed_chunker_splits_text()
    test_end_to_end_persistence_and_hybrid()

    print("All offline tests passed!")
