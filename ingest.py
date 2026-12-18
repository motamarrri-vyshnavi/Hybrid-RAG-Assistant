
#!/usr/bin/env python
"""CLI ingestion for the Hybrid RAG Assistant.

Examples:
    python ingest.py data/sample
    python ingest.py report.pdf notes.md
    python ingest.py --list
    python ingest.py --delete report.pdf
    python ingest.py data/sample --force
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline
from rag.store import VectorStore


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

log = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Configure and parse CLI arguments."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "paths",
        nargs="*",
        help="Files or folders to ingest",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest documents even if unchanged",
    )

    operations = parser.add_mutually_exclusive_group()

    operations.add_argument(
        "--list",
        action="store_true",
        help="List indexed documents",
    )

    operations.add_argument(
        "--delete",
        metavar="NAME",
        help="Delete an indexed document by name",
    )

    return parser.parse_args()


def collect_files(paths: list[str]) -> list[Path]:
    """Collect supported files from individual paths or folders."""

    collected: dict[str, Path] = {}

    for input_path in paths:

        path = Path(input_path)

        if not path.exists():
            log.warning("Path not found: %s", path)
            continue

        if path.is_file():

            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                resolved = path.resolve()
                collected[str(resolved).lower()] = resolved
            else:
                log.warning("Unsupported file type: %s", path)

        elif path.is_dir():

            try:
                for file_path in sorted(path.rglob("*")):

                    if not file_path.is_file():
                        continue

                    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                        continue

                    resolved = file_path.resolve()
                    collected[str(resolved).lower()] = resolved

            except OSError as exc:
                log.error(
                    "Unable to scan directory %s: %s",
                    path,
                    exc,
                )

        else:
            log.warning("Path is neither a regular file nor directory: %s", path)

    return list(collected.values())


def list_documents(store: VectorStore) -> int:
    """Display indexed documents."""

    documents = store.list_documents()

    if not documents:
        print("No documents are currently indexed.")
    else:
        print("\nIndexed documents:")
        print("-" * 85)

        for document in documents:
            print(
                f"{document['name'][:50]:50s} "
                f"{document['n_chunks']:5d} chunks   "
                f"{document['created_at']}"
            )

    print("\nIndex statistics:")
    print(store.stats())

    return 0


def delete_document(store: VectorStore, name: str) -> int:
    """Delete an indexed document."""

    try:
        deleted = store.delete_document(name)

        if deleted:
            print(f"Successfully deleted: {name}")
            return 0

        print(f"Document not found: {name}")
        return 1

    except Exception:
        log.exception("Document deletion failed: %s", name)
        return 1


def ingest_files(
    files: list[Path],
    settings: Settings,
    store: VectorStore,
    force: bool = False,
) -> int:
    """Ingest collected documents using the RAG pipeline."""

    try:
        client = GeminiClient(settings)
        pipeline = IngestionPipeline(store, client, settings)

    except Exception:
        log.exception("Unable to initialize Gemini or ingestion pipeline.")
        return 1

    successful = 0
    skipped = 0
    failed = 0

    for file_path in files:

        print(f"\n-> {file_path}")

        last_stage = {"value": ""}

        def progress(stage: str, fraction: float) -> None:
            if stage != last_stage["value"]:
                last_stage["value"] = stage

                fraction = min(max(fraction, 0.0), 1.0)

                print(
                    f"   {fraction * 100:5.1f}%  {stage}",
                    flush=True,
                )

        try:
            result = pipeline.ingest_path(
                file_path,
                force=force,
                progress=progress,
            )

            print(
                f"   {result.status}: "
                f"{result.n_chunks} chunks"
            )

            if result.status == "ingested":
                successful += 1
            elif result.status == "skipped":
                skipped += 1
            else:
                log.warning(
                    "Unexpected ingestion status: %s",
                    result.status,
                )
                failed += 1

        except Exception as exc:
            failed += 1

            log.exception(
                "Failed to ingest document: %s",
                file_path,
            )

            print(
                f"   ERROR: {type(exc).__name__}: {exc}"
            )

    print("\n" + "=" * 45)
    print("INGESTION SUMMARY")
    print("=" * 45)
    print(f"Successful : {successful}")
    print(f"Skipped    : {skipped}")
    print(f"Failed     : {failed}")
    print(f"Total      : {len(files)}")

    print("\nIndex statistics:")
    print(store.stats())

    return 1 if failed else 0


def main() -> int:
    """CLI application entry point."""

    args = parse_arguments()

    if args.force and (args.list or args.delete):
        print("--force can only be used during ingestion.")
        return 1

    if (args.list or args.delete) and args.paths:
        print("Do not provide file paths with --list or --delete.")
        return 1

    if not (args.list or args.delete) and not args.paths:
        print("Please provide files or folders to ingest.")
        print("Use --help to see available commands.")
        return 1

    store = None

    try:
        settings = Settings.from_env()

        # Initialize the vector store.
        store = VectorStore(
            settings.index_dir,
            settings.embed_dim,
        )

        if args.list:
            return list_documents(store)

        if args.delete:
            return delete_document(store, args.delete)

        # Collect supported input files.
        files = collect_files(args.paths)

        if not files:
            print("No supported files found.")
            return 1

        print(f"Found {len(files)} supported file(s).")

        return ingest_files(
            files=files,
            settings=settings,
            store=store,
            force=args.force,
        )

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        return 130

    except Exception:
        log.exception("CLI operation failed.")
        return 1

    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                log.exception("Failed to close vector store.")


if __name__ == "__main__":
    sys.exit(main())
