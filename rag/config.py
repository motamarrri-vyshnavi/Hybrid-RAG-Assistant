
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


@dataclass(frozen=True)
class Settings:

    # Gemini
    api_key: str = ""
    embed_model: str = "gemini-embedding-001"
    gen_model: str = "gemini-2.5-flash"
    embed_dim: int = 768
    embed_batch_size: int = 32
    embed_min_interval: float = 0.7
    max_retries: int = 6

    # Storage
    data_dir: Path = BASE_DIR / "data"

    # Fixed chunking
    chunk_size: int = 1000
    chunk_overlap: int = 100

    # Retrieval
    top_k: int = 5
    fusion: str = "rrf"
    alpha: float = 0.5
    rrf_k: int = 60
    candidate_multiplier: int = 4

    def __post_init__(self):
        if self.embed_dim <= 0:
            raise ValueError("embed_dim must be positive")

        if self.embed_batch_size <= 0:
            raise ValueError("embed_batch_size must be positive")

        if self.embed_min_interval < 0:
            raise ValueError("embed_min_interval cannot be negative")

        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be between 0 and chunk_size")

        if self.top_k <= 0:
            raise ValueError("top_k must be positive")

        if self.fusion not in {"rrf", "weighted"}:
            raise ValueError("fusion must be 'rrf' or 'weighted'")

        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        if self.rrf_k <= 0 or self.candidate_multiplier <= 0:
            raise ValueError("rrf_k and candidate_multiplier must be positive")

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @classmethod
    def from_env(cls) -> "Settings":

        data_dir = Path(
            os.getenv("DATA_DIR", str(BASE_DIR / "data"))
        )

        if not data_dir.is_absolute():
            data_dir = (BASE_DIR / data_dir).resolve()

        return cls(
            api_key=(
                os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
                or ""
            ),
            embed_model=os.getenv(
                "GEMINI_EMBED_MODEL", "gemini-embedding-001"
            ),
            gen_model=os.getenv(
                "GEMINI_GEN_MODEL", "gemini-2.5-flash"
            ),
            embed_dim=get_int("EMBED_DIM", 768),
            embed_batch_size=get_int("EMBED_BATCH_SIZE", 32),
            embed_min_interval=get_float("EMBED_MIN_INTERVAL", 0.7),
            max_retries=get_int("MAX_RETRIES", 6),
            data_dir=data_dir,
            chunk_size=get_int("CHUNK_SIZE", 1000),
            chunk_overlap=get_int("CHUNK_OVERLAP", 100),
            top_k=get_int("TOP_K", 5),
            fusion=os.getenv("FUSION", "rrf").lower(),
            alpha=get_float("ALPHA", 0.5),
            rrf_k=get_int("RRF_K", 60),
            candidate_multiplier=get_int("CANDIDATE_MULTIPLIER", 4),
        )
