
#!/usr/bin/env python
"""CLI question answering for the Hybrid RAG Assistant.

Examples:
    python query.py "What is semantic chunking?"
    python query.py "What is Invest Telangana?" --top-k 5
    python query.py "Explain the investment pledges" --alpha 0.7
    python query.py "What are the key sectors?" --fusion weighted
    python query.py "What is Invest Telangana?" --retrieve-only
"""

from __future__ import annotations

import argparse
import logging
import math
import sys

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.pipeline import RAGPipeline
from rag.store import VectorStore


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

log = logging.getLogger(__name__)


def positive_int(value: str) -> int:
    """Validate positive integer arguments."""

    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Value must be an integer."
        ) from exc

    if number <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero."
        )

    return number


def valid_alpha(value: str) -> float:
    """Validate dense/BM25 weighting."""

    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Alpha must be a number."
        ) from exc

    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError(
            "Alpha must be between 0.0 and 1.0."
        )

    return number


def parse_arguments() -> argparse.Namespace:
    """Configure and parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Ask questions about your indexed documents."
    )

    parser.add_argument(
        "question",
        help="Question to ask the RAG assistant.",
    )

    parser.add_argument(
        "--top-k",
        type=positive_int,
        default=5,
        help="Number of chunks to retrieve (default: 5).",
    )

    parser.add_argument(
        "--alpha",
        type=valid_alpha,
        default=0.5,
        help="Dense/BM25 weight: 1=dense only, 0=BM25 only.",
    )

    parser.add_argument(
        "--fusion",
        choices=["rrf", "weighted"],
        default="rrf",
        help="Hybrid fusion method (default: rrf).",
    )

    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Retrieve sources without generating an answer.",
    )

    return parser.parse_args()


def display_sources(hits) -> None:
    """Display retrieved document sources."""

    print("\n--- Sources ---")

    if not hits:
        print("No relevant document chunks were found.")
        return

    for index, hit in enumerate(hits, start=1):

        chunk = hit.chunk

        page = (
            f" p.{chunk.page}"
            if chunk.page is not None
            else ""
        )

        print(
            f"\n[{index}] {chunk.doc_name}{page} "
            f"score={hit.score:.4f} "
            f"dense#{hit.dense_rank or '–'} "
            f"bm25#{hit.bm25_rank or '–'}"
        )

        preview = chunk.text[:200].replace("\n", " ")

        if len(chunk.text) > 200:
            preview += "..."

        print(f"    {preview}")


def main() -> int:
    """Run the question-answering CLI."""

    args = parse_arguments()

    if not args.question.strip():
        print("Error: Question cannot be empty.")
        return 1

    store = None

    try:
        # Load application configuration.
        settings = Settings.from_env()

        # Initialize vector store.
        store = VectorStore(
            settings.index_dir,
            settings.embed_dim,
        )

        # Check whether documents are indexed.
        stats = store.stats()

        if stats["chunks"] == 0:
            print(
                "No documents are indexed yet. "
                "Run ingest.py to add documents first."
            )
            return 1

        # Initialize Gemini client and RAG pipeline.
        client = GeminiClient(settings)

        rag = RAGPipeline(
            store,
            client,
            settings,
        )

        print(f"\nQuestion: {args.question}")
        print(
            f"Retrieval settings: top_k={args.top_k}, "
            f"alpha={args.alpha}, fusion={args.fusion}"
        )

        # Retrieve relevant document chunks.
        print("\nRetrieving relevant documents...")

        hits = rag.retrieve(
            args.question,
            top_k=args.top_k,
            alpha=args.alpha,
            fusion=args.fusion,
        )

        if not hits:
            print(
                "\nNo relevant information was found "
                "in the indexed documents."
            )

            display_sources(hits)
            return 0

        # Generate answer unless retrieval-only is selected.
        if not args.retrieve_only:

            print("\n--- Answer ---")

            try:
                for piece in rag.stream_answer(
                    args.question,
                    hits,
                ):
                    print(
                        piece,
                        end="",
                        flush=True,
                    )

                print()

            except Exception:
                print("\n\nAnswer generation failed.")
                raise

        else:
            print(
                "\nRetrieval-only mode enabled. "
                "Skipping answer generation."
            )

        # Display document sources.
        display_sources(hits)

        return 0

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        return 130

    except Exception as exc:
        log.exception("Question-answering operation failed.")

        print(
            f"\nError: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 1

    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                log.exception("Failed to close vector store.")


if __name__ == "__main__":
    sys.exit(main())
