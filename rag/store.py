
"""Persistent vector store using SQLite and FAISS.

SQLite stores documents, chunks, metadata and raw embeddings.
FAISS provides fast vector similarity search.

The FAISS index can be rebuilt from SQLite if missing or corrupted.
"""

from __future__ import annotations

import os
import logging
import sqlite3
import threading

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import faiss
import numpy as np


logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    chunk_idx: int
    page: Optional[int]
    text: str


class VectorStore:

    def __init__(self, index_dir: Path, dim: int):

        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("Embedding dimension must be a positive integer")

        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

        self.dim = dim

        self.index_path = self.dir / "faiss.index"

        self.lock = threading.RLock()

        self.conn = sqlite3.connect(
            self.dir / "chunks.db",
            check_same_thread=False,
        )

        self.conn.row_factory = sqlite3.Row

        self._init_db()

        self.index = self._load_or_rebuild()

    # ---------------------------------------------------------
    # DATABASE SETUP
    # ---------------------------------------------------------

    def _init_db(self) -> None:

        with self.lock:

            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA journal_mode = WAL")

            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta(
                    key TEXT PRIMARY KEY,
                    value TEXT
                );

                CREATE TABLE IF NOT EXISTS documents(
                    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    sha256 TEXT NOT NULL,
                    n_chunks INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL
                        REFERENCES documents(doc_id)
                        ON DELETE CASCADE,
                    chunk_idx INTEGER NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc
                ON chunks(doc_id);
                """
            )

            row = self.conn.execute(
                "SELECT value FROM meta WHERE key='dim'"
            ).fetchone()

            if row is None:

                self.conn.execute(
                    "INSERT INTO meta VALUES('dim', ?)",
                    (str(self.dim),),
                )

                self.conn.commit()

            elif int(row["value"]) != self.dim:

                raise ValueError(
                    f"Embedding dimension mismatch. "
                    f"Existing: {row['value']}, Current: {self.dim}. "
                    f"Use the existing dimension or create a fresh index."
                )

    # ---------------------------------------------------------
    # FAISS INDEX
    # ---------------------------------------------------------

    def _new_index(self) -> faiss.Index:

        # Inner product on normalized vectors = cosine similarity.

        return faiss.IndexIDMap2(
            faiss.IndexFlatIP(self.dim)
        )

    def _count(self) -> int:

        return self.conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

    def _load_or_rebuild(self) -> faiss.Index:

        if self.index_path.exists():

            try:

                idx = faiss.read_index(str(self.index_path))

                if (
                    idx.d == self.dim
                    and idx.ntotal == self._count()
                ):

                    return idx

                logger.warning(
                    "FAISS index is inconsistent. Rebuilding."
                )

            except (RuntimeError, OSError, ValueError) as exc:

                logger.warning(
                    "Could not load FAISS index: %s",
                    exc,
                )

        return self.rebuild_index()

    def rebuild_index(self) -> faiss.Index:

        with self.lock:

            idx = self._new_index()

            rows = self.conn.execute(
                "SELECT id, embedding FROM chunks ORDER BY id"
            ).fetchall()

            if rows:

                ids = np.asarray(
                    [row["id"] for row in rows],
                    dtype=np.int64,
                )

                vectors = []

                for row in rows:

                    vector = np.frombuffer(
                        row["embedding"],
                        dtype=np.float32,
                    )

                    if vector.size != self.dim:
                        raise ValueError(
                            "Stored embedding dimension mismatch"
                        )

                    vectors.append(vector)

                embeddings = np.ascontiguousarray(
                    np.vstack(vectors),
                    dtype=np.float32,
                )

                if not np.all(np.isfinite(embeddings)):
                    raise ValueError(
                        "Stored embeddings contain invalid values"
                    )

                idx.add_with_ids(embeddings, ids)

            self.index = idx

            self._save()

            return idx

    def _save(self) -> None:

        tmp = self.index_path.with_suffix(".tmp")

        try:

            faiss.write_index(self.index, str(tmp))

            os.replace(tmp, self.index_path)

        except Exception:

            if tmp.exists():
                tmp.unlink()

            logger.exception("Failed to save FAISS index")

            raise

    def reload(self) -> None:

        """Reload or rebuild FAISS index from SQLite."""

        with self.lock:

            self.index = self._load_or_rebuild()

    # ---------------------------------------------------------
    # VALIDATION
    # ---------------------------------------------------------

    def _validate_embeddings(
        self,
        embeddings: np.ndarray,
        expected_count: Optional[int] = None,
    ) -> np.ndarray:

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a 2D array"
            )

        if embeddings.shape[1] != self.dim:
            raise ValueError(
                f"Expected embedding dimension {self.dim}, "
                f"received {embeddings.shape[1]}"
            )

        if expected_count is not None:
            if embeddings.shape[0] != expected_count:
                raise ValueError(
                    "Number of chunks must match number of embeddings"
                )

        if not np.all(np.isfinite(embeddings)):
            raise ValueError(
                "Embeddings contain invalid values"
            )

        return np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

    # ---------------------------------------------------------
    # DOCUMENT WRITES
    # ---------------------------------------------------------

    def add_document(
        self,
        name: str,
        sha256: str,
        pieces: list[dict],
        embeddings: np.ndarray,
    ) -> int:

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Document name cannot be empty")

        if not isinstance(sha256, str) or not sha256.strip():
            raise ValueError("Document hash cannot be empty")

        embeddings = self._validate_embeddings(
            embeddings,
            expected_count=len(pieces),
        )

        if not pieces:
            raise ValueError("Document must contain at least one chunk")

        for piece in pieces:

            if not isinstance(piece.get("text"), str):
                raise ValueError("Chunk text must be a string")

            if not piece["text"].strip():
                raise ValueError("Chunk text cannot be empty")

            if "chunk_idx" not in piece:
                raise ValueError("Each chunk must have chunk_idx")

        with self.lock:

            old_index = faiss.clone_index(self.index)

            try:

                with self.conn:

                    self.delete_document(name)

                    cur = self.conn.execute(
                        """
                        INSERT INTO documents
                        (name, sha256, n_chunks, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            name.strip(),
                            sha256,
                            len(pieces),
                            datetime.now(timezone.utc).isoformat(
                                timespec="seconds"
                            ),
                        ),
                    )

                    doc_id = cur.lastrowid

                    ids = []

                    for piece, embedding in zip(pieces, embeddings):

                        cur = self.conn.execute(
                            """
                            INSERT INTO chunks
                            (doc_id, chunk_idx, page, text, embedding)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                doc_id,
                                piece["chunk_idx"],
                                piece.get("page"),
                                piece["text"],
                                embedding.tobytes(),
                            ),
                        )

                        ids.append(cur.lastrowid)

                self.index.add_with_ids(
                    embeddings,
                    np.asarray(ids, dtype=np.int64),
                )

                self._save()

                return doc_id

            except Exception:

                self.index = old_index

                try:
                    self.rebuild_index()
                except Exception:
                    logger.exception(
                        "Failed to restore FAISS index after write failure"
                    )

                raise

    def delete_document(self, name: str) -> bool:

        with self.lock:

            row = self.conn.execute(
                "SELECT doc_id FROM documents WHERE name=?",
                (name,),
            ).fetchone()

            if row is None:
                return False

            ids = [
                r[0]
                for r in self.conn.execute(
                    "SELECT id FROM chunks WHERE doc_id=?",
                    (row["doc_id"],),
                )
            ]

            old_index = faiss.clone_index(self.index)

            try:

                if ids:

                    self.index.remove_ids(
                        np.asarray(ids, dtype=np.int64)
                    )

                with self.conn:

                    self.conn.execute(
                        "DELETE FROM documents WHERE doc_id=?",
                        (row["doc_id"],),
                    )

                self._save()

                return True

            except Exception:

                self.index = old_index

                logger.exception(
                    "Failed to delete document: %s",
                    name,
                )

                raise

    # ---------------------------------------------------------
    # SEARCH
    # ---------------------------------------------------------

    def search(
        self,
        qvec: np.ndarray,
        k: int,
    ) -> list[tuple[int, float]]:

        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")

        qvec = np.asarray(qvec, dtype=np.float32)

        if qvec.size != self.dim:
            raise ValueError(
                f"Expected query dimension {self.dim}, "
                f"received {qvec.size}"
            )

        if not np.all(np.isfinite(qvec)):
            raise ValueError(
                "Query embedding contains invalid values"
            )

        q = np.ascontiguousarray(
            qvec.reshape(1, -1),
            dtype=np.float32,
        )

        with self.lock:

            if self.index.ntotal == 0:
                return []

            scores, ids = self.index.search(
                q,
                min(k, self.index.ntotal),
            )

            return [
                (int(chunk_id), float(score))
                for chunk_id, score in zip(ids[0], scores[0])
                if chunk_id != -1
            ]

    # ---------------------------------------------------------
    # DOCUMENT READS
    # ---------------------------------------------------------

    def get_chunks(
        self,
        ids: list[int],
    ) -> dict[int, Chunk]:

        if not ids:
            return {}

        with self.lock:

            placeholders = ",".join("?" for _ in ids)

            rows = self.conn.execute(
                f"""
                SELECT c.id, c.doc_id, d.name,
                       c.chunk_idx, c.page, c.text
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.id IN ({placeholders})
                """,
                ids,
            ).fetchall()

        return {
            row["id"]: Chunk(
                row["id"],
                row["doc_id"],
                row["name"],
                row["chunk_idx"],
                row["page"],
                row["text"],
            )
            for row in rows
        }

    def all_texts(self) -> list[tuple[int, str]]:

        with self.lock:

            rows = self.conn.execute(
                "SELECT id, text FROM chunks ORDER BY id"
            ).fetchall()

            return [
                (row["id"], row["text"])
                for row in rows
            ]

    def signature(self) -> tuple[int, int]:

        with self.lock:

            row = self.conn.execute(
                """
                SELECT COUNT(*), COALESCE(MAX(id), 0)
                FROM chunks
                """
            ).fetchone()

            return int(row[0]), int(row[1])

    def get_document(self, name: str) -> Optional[dict]:

        with self.lock:

            row = self.conn.execute(
                "SELECT * FROM documents WHERE name=?",
                (name,),
            ).fetchone()

            return dict(row) if row else None

    def list_documents(self) -> list[dict]:

        with self.lock:

            rows = self.conn.execute(
                """
                SELECT * FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()

            return [dict(row) for row in rows]

    def stats(self) -> dict:

        with self.lock:

            n_docs = self.conn.execute(
                "SELECT COUNT(*) FROM documents"
            ).fetchone()[0]

            return {
                "documents": n_docs,
                "chunks": self._count(),
                "vectors": int(self.index.ntotal),
                "dim": self.dim,
            }

    # ---------------------------------------------------------
    # CLEANUP
    # ---------------------------------------------------------

    def close(self) -> None:

        with self.lock:
            self.conn.close()
