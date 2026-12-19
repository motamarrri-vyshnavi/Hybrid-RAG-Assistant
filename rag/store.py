
"""
Persistent vector store using SQLite and FAISS.

SQLite stores:
- Documents
- Text chunks
- Chunk metadata
- Raw embeddings

FAISS provides fast vector similarity search.

Features:
- Persistent SQLite storage
- FAISS vector indexing
- Automatic FAISS index rebuilding
- Embedding validation
- Thread-safe operations
- Database connection cleanup
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import faiss
import numpy as np


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# DATA MODEL
# ---------------------------------------------------------

@dataclass
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    chunk_idx: int
    page: Optional[int]
    text: str


# ---------------------------------------------------------
# VECTOR STORE
# ---------------------------------------------------------

class VectorStore:

    def __init__(self, index_dir: Path, dim: int):

        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("Embedding dimension must be a positive integer")

        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

        self.dim = dim
        self.index_path = self.dir / "faiss.index"

        self.lock = threading.RLock()
        self._closed = False

        self.conn = sqlite3.connect(
            self.dir / "chunks.db",
            check_same_thread=False,
            timeout=30.0,
        )

        self.conn.row_factory = sqlite3.Row

        try:
            self._init_db()
            self.index = self._load_or_rebuild()

        except Exception:
            self.conn.close()
            self._closed = True
            raise

    # -----------------------------------------------------
    # DATABASE SETUP
    # -----------------------------------------------------

    def _check_open(self):

        if self._closed:
            raise RuntimeError("VectorStore is already closed")

    def _init_db(self):

        with self.lock:

            self._check_open()

            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA busy_timeout = 30000")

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
                "SELECT value FROM meta WHERE key = 'dim'"
            ).fetchone()

            if row is None:

                self.conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    ("dim", str(self.dim)),
                )

                self.conn.commit()

            elif int(row["value"]) != self.dim:

                raise ValueError(
                    f"Embedding dimension mismatch. "
                    f"Existing: {row['value']}, Current: {self.dim}"
                )

    # -----------------------------------------------------
    # FAISS INDEX
    # -----------------------------------------------------

    def _new_index(self):

        return faiss.IndexIDMap2(
            faiss.IndexFlatIP(self.dim)
        )

    def _count(self):

        return self.conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

    def _load_or_rebuild(self):

        self._check_open()

        if self.index_path.exists():

            try:

                index = faiss.read_index(
                    str(self.index_path)
                )

                if (
                    index.d == self.dim
                    and index.ntotal == self._count()
                ):
                    return index

                logger.warning(
                    "FAISS index inconsistent. Rebuilding."
                )

            except Exception:

                logger.exception(
                    "FAISS index could not be loaded. Rebuilding."
                )

        return self.rebuild_index()

    def rebuild_index(self):

        with self.lock:

            self._check_open()

            index = self._new_index()

            rows = self.conn.execute(
                """
                SELECT id, embedding
                FROM chunks
                ORDER BY id
                """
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

                index.add_with_ids(embeddings, ids)

            self.index = index
            self._save()

            return index

    def _save(self):

        temporary_path = self.index_path.with_suffix(".tmp")

        try:

            faiss.write_index(
                self.index,
                str(temporary_path),
            )

            os.replace(
                temporary_path,
                self.index_path,
            )

        except Exception:

            if temporary_path.exists():
                temporary_path.unlink()

            logger.exception("FAISS index save failed")
            raise

    def reload(self):

        with self.lock:

            self._check_open()
            self.index = self._load_or_rebuild()

    # -----------------------------------------------------
    # EMBEDDING VALIDATION
    # -----------------------------------------------------

    def _validate_embeddings(
        self,
        embeddings,
        expected_count=None,
    ):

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
                f"Expected dimension {self.dim}, "
                f"received {embeddings.shape[1]}"
            )

        if expected_count is not None:
            if embeddings.shape[0] != expected_count:
                raise ValueError(
                    "Chunk and embedding counts do not match"
                )

        if not np.all(np.isfinite(embeddings)):
            raise ValueError(
                "Embeddings contain invalid values"
            )

        return np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

    # -----------------------------------------------------
    # DOCUMENT INSERTION
    # -----------------------------------------------------

    def add_document(
        self,
        name: str,
        sha256: str,
        pieces: list[dict],
        embeddings: np.ndarray,
    ) -> int:

        with self.lock:

            self._check_open()

            if not isinstance(name, str) or not name.strip():
                raise ValueError("Document name cannot be empty")

            if not isinstance(sha256, str) or not sha256.strip():
                raise ValueError("Document hash cannot be empty")

            if not pieces:
                raise ValueError("Document must contain chunks")

            embeddings = self._validate_embeddings(
                embeddings,
                expected_count=len(pieces),
            )

            for piece in pieces:

                if not isinstance(piece.get("text"), str):
                    raise ValueError("Chunk text must be a string")

                if not piece["text"].strip():
                    raise ValueError("Chunk text cannot be empty")

                if "chunk_idx" not in piece:
                    raise ValueError("Missing chunk_idx")

            old_index = faiss.clone_index(self.index)

            try:

                with self.conn:

                    self.delete_document(name)

                    cursor = self.conn.execute(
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

                    doc_id = cursor.lastrowid

                    ids = []

                    for piece, embedding in zip(pieces, embeddings):

                        cursor = self.conn.execute(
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

                        ids.append(cursor.lastrowid)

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
                        "Failed to restore FAISS index"
                    )

                raise

    # -----------------------------------------------------
    # DOCUMENT DELETION
    # -----------------------------------------------------

    def delete_document(self, name: str) -> bool:

        with self.lock:

            self._check_open()

            row = self.conn.execute(
                "SELECT doc_id FROM documents WHERE name = ?",
                (name,),
            ).fetchone()

            if row is None:
                return False

            ids = [
                item[0]
                for item in self.conn.execute(
                    "SELECT id FROM chunks WHERE doc_id = ?",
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
                        "DELETE FROM documents WHERE doc_id = ?",
                        (row["doc_id"],),
                    )

                self._save()

                return True

            except Exception:

                self.index = old_index

                logger.exception(
                    "Document deletion failed: %s",
                    name,
                )

                raise

    # -----------------------------------------------------
    # VECTOR SEARCH
    # -----------------------------------------------------

    def search(self, qvec: np.ndarray, k: int):

        with self.lock:

            self._check_open()

            if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
                raise ValueError("k must be a positive integer")

            qvec = np.asarray(
                qvec,
                dtype=np.float32,
            )

            if qvec.size != self.dim:
                raise ValueError(
                    "Query embedding dimension mismatch"
                )

            if not np.all(np.isfinite(qvec)):
                raise ValueError(
                    "Query embedding contains invalid values"
                )

            query = np.ascontiguousarray(
                qvec.reshape(1, -1),
                dtype=np.float32,
            )

            if self.index.ntotal == 0:
                return []

            scores, ids = self.index.search(
                query,
                min(k, self.index.ntotal),
            )

            return [
                (int(chunk_id), float(score))
                for chunk_id, score in zip(ids[0], scores[0])
                if chunk_id != -1
            ]

    # -----------------------------------------------------
    # CHUNK RETRIEVAL
    # -----------------------------------------------------

    def get_chunks(self, ids: list[int]):

        with self.lock:

            self._check_open()

            if not ids:
                return {}

            placeholders = ",".join(
                "?" for _ in ids
            )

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

    def all_texts(self):

        with self.lock:

            self._check_open()

            rows = self.conn.execute(
                "SELECT id, text FROM chunks ORDER BY id"
            ).fetchall()

            return [
                (row["id"], row["text"])
                for row in rows
            ]

    def signature(self):

        with self.lock:

            self._check_open()

            row = self.conn.execute(
                """
                SELECT COUNT(*), COALESCE(MAX(id), 0)
                FROM chunks
                """
            ).fetchone()

            return int(row[0]), int(row[1])

    # -----------------------------------------------------
    # DOCUMENT INFORMATION
    # -----------------------------------------------------

    def get_document(self, name: str):

        with self.lock:

            self._check_open()

            row = self.conn.execute(
                "SELECT * FROM documents WHERE name = ?",
                (name,),
            ).fetchone()

            return dict(row) if row else None

    def list_documents(self):

        with self.lock:

            self._check_open()

            rows = self.conn.execute(
                """
                SELECT * FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()

            return [dict(row) for row in rows]

    def stats(self):

        with self.lock:

            self._check_open()

            documents = self.conn.execute(
                "SELECT COUNT(*) FROM documents"
            ).fetchone()[0]

            return {
                "documents": documents,
                "chunks": self._count(),
                "vectors": int(self.index.ntotal),
                "dim": self.dim,
            }

    # -----------------------------------------------------
    # CLEANUP
    # -----------------------------------------------------

    def close(self):

        with self.lock:

            if self._closed:
                return

            try:
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                logger.exception("WAL checkpoint failed")

            self.conn.close()
            self._closed = True

    def __enter__(self):

        self._check_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()
        return False
