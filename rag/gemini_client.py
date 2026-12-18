
"""Gemini SDK wrapper for embeddings and text generation with retry handling."""
from __future__ import annotations

import logging
import math
import re
import time
from typing import Callable, Iterator, Optional

import numpy as np
from google import genai
from google.genai import errors, types

from .config import Settings

log = logging.getLogger(__name__)

_RETRY_HINT = re.compile(
    r"retry(?:\s+in|Delay\W+)\s*([\d.]+)\s*s",
    re.IGNORECASE,
)


class GeminiClient:
    def __init__(self, settings: Settings):
        if not settings.api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Put it in .env or enter it in the UI."
            )

        if settings.max_retries <= 0:
            raise ValueError("max_retries must be greater than 0.")

        if settings.embed_batch_size <= 0:
            raise ValueError("embed_batch_size must be greater than 0.")

        if settings.embed_dim <= 0:
            raise ValueError("embed_dim must be greater than 0.")

        if settings.embed_min_interval < 0:
            raise ValueError("embed_min_interval cannot be negative.")

        self.s = settings
        self.dim = settings.embed_dim
        self.client = genai.Client(api_key=settings.api_key)
        self._last_embed_call = 0.0

    # ---------------------------------------------------------
    # Retry helpers
    # ---------------------------------------------------------

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        return getattr(exc, "code", None) in (429, 500, 503, 504)

    @staticmethod
    def _server_delay(exc: Exception) -> Optional[float]:
        match = _RETRY_HINT.search(str(exc))

        if match:
            try:
                return float(match.group(1)) + 1.0
            except ValueError:
                return None

        return None

    def _call(self, fn: Callable):
        delay = 2.0

        for attempt in range(self.s.max_retries):
            try:
                return fn()

            except errors.APIError as exc:
                if (
                    not self._retryable(exc)
                    or attempt == self.s.max_retries - 1
                ):
                    log.error("Gemini API request failed: %s", exc)
                    raise

                wait = self._server_delay(exc) or delay

                log.warning(
                    "Gemini API error %s. Retrying in %.1f seconds "
                    "(attempt %d/%d).",
                    exc.code,
                    wait,
                    attempt + 1,
                    self.s.max_retries,
                )

                time.sleep(wait)
                delay = min(delay * 2, 60.0)

        raise RuntimeError("Gemini API request failed after all retries.")

    # ---------------------------------------------------------
    # Input validation
    # ---------------------------------------------------------

    @staticmethod
    def _validate_prompt(prompt: str, temperature: float) -> None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0.0 <= temperature <= 2.0
        ):
            raise ValueError("Temperature must be between 0 and 2.")

    # ---------------------------------------------------------
    # Embeddings
    # ---------------------------------------------------------

    def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """
        Return L2-normalized float32 embeddings.

        Shape: (number of texts, embedding dimension)

        Supported task types:
        RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY, SEMANTIC_SIMILARITY
        """

        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings.")

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("All input texts must be non-empty strings.")

        valid_task_types = {
            "RETRIEVAL_DOCUMENT",
            "RETRIEVAL_QUERY",
            "SEMANTIC_SIMILARITY",
        }

        if task_type not in valid_task_types:
            raise ValueError(f"Unsupported embedding task type: {task_type}")

        vectors: list[list[float]] = []
        batch_size = self.s.embed_batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            # Respect the configured embedding request interval.
            wait = self.s.embed_min_interval - (
                time.monotonic() - self._last_embed_call
            )

            if wait > 0:
                time.sleep(wait)

            response = self._call(
                lambda b=batch: self.client.models.embed_content(
                    model=self.s.embed_model,
                    contents=b,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dim,
                    ),
                )
            )

            self._last_embed_call = time.monotonic()

            if not response.embeddings:
                raise ValueError("Gemini returned an empty embedding response.")

            if len(response.embeddings) != len(batch):
                raise ValueError(
                    "Gemini returned an unexpected number of embeddings."
                )

            for embedding in response.embeddings:
                if embedding.values is None:
                    raise ValueError("Gemini returned an empty embedding vector.")

                vectors.append(embedding.values)

            if progress:
                progress(min(i + batch_size, len(texts)), len(texts))

        arr = np.asarray(vectors, dtype=np.float32)

        if arr.ndim != 2:
            raise ValueError("Gemini returned invalid embedding dimensions.")

        expected_shape = (len(texts), self.dim)

        if arr.shape != expected_shape:
            raise ValueError(
                f"Expected embeddings shape {expected_shape}, "
                f"but received {arr.shape}."
            )

        if not np.isfinite(arr).all():
            raise ValueError("Gemini returned non-finite embedding values.")

        # Normalize vectors so FAISS inner product works as cosine similarity.
        norms = np.linalg.norm(arr, axis=1, keepdims=True)

        if np.any(norms == 0):
            raise ValueError("Gemini returned a zero-length embedding vector.")

        return arr / norms

    # ---------------------------------------------------------
    # Generation configuration
    # ---------------------------------------------------------

    def _gen_config(
        self,
        system: Optional[str],
        temperature: float,
    ):
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
        )

    # ---------------------------------------------------------
    # Normal text generation
    # ---------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
    ) -> str:

        self._validate_prompt(prompt, temperature)

        response = self._call(
            lambda: self.client.models.generate_content(
                model=self.s.gen_model,
                contents=prompt,
                config=self._gen_config(system, temperature),
            )
        )

        result = response.text

        if not result:
            log.warning("Gemini returned an empty generation response.")
            return ""

        return result.strip()

    # ---------------------------------------------------------
    # Streaming text generation
    # ---------------------------------------------------------

    def generate_stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Iterator[str]:

        self._validate_prompt(prompt, temperature)

        delay = 2.0

        for attempt in range(self.s.max_retries):
            started = False

            try:
                stream = self.client.models.generate_content_stream(
                    model=self.s.gen_model,
                    contents=prompt,
                    config=self._gen_config(system, temperature),
                )

                for chunk in stream:
                    if chunk.text:
                        started = True
                        yield chunk.text

                return

            except errors.APIError as exc:
                # Do not retry after sending partial output to the user.
                if (
                    started
                    or not self._retryable(exc)
                    or attempt == self.s.max_retries - 1
                ):
                    log.error("Gemini streaming request failed: %s", exc)
                    raise

                wait = self._server_delay(exc) or delay

                log.warning(
                    "Gemini streaming API error %s. "
                    "Retrying in %.1f seconds (attempt %d/%d).",
                    exc.code,
                    wait,
                    attempt + 1,
                    self.s.max_retries,
                )

                time.sleep(wait)
                delay = min(delay * 2, 60.0)
