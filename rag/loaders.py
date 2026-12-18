
"""Document loaders: PDF, DOCX, TXT and Markdown."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}

MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB

log = logging.getLogger(__name__)


@dataclass
class Segment:
    """A text segment extracted from a document."""
    text: str
    page: Optional[int] = None


def _clean(text: str) -> str:
    """Clean extracted document text."""
    if not isinstance(text, str):
        return ""

    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _validate_file(path: Path) -> str:
    """Validate file existence, type and size."""

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        file_size = path.stat().st_size
    except OSError as exc:
        raise OSError(f"Unable to access file: {path}") from exc

    if file_size == 0:
        raise ValueError("The selected file is empty.")

    if file_size > MAX_FILE_SIZE_BYTES:
        raise ValueError("File exceeds the maximum allowed size of 50 MB.")

    return ext


def _load_pdf(path: Path) -> list[Segment]:
    """Extract text from PDF, preserving page numbers."""

    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))

        if reader.is_encrypted:
            decrypted = reader.decrypt("")

            if not decrypted:
                raise ValueError(
                    "PDF is password-protected. "
                    "Please provide an unlocked PDF."
                )

        segments = []

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                extracted_text = page.extract_text() or ""
                cleaned_text = _clean(extracted_text)

                if cleaned_text:
                    segments.append(
                        Segment(text=cleaned_text, page=page_number)
                    )

            except Exception as exc:
                log.warning(
                    "Could not extract PDF page %d from %s: %s",
                    page_number,
                    path.name,
                    exc,
                )

        if not segments:
            raise ValueError(
                "No extractable text found in PDF. "
                "It may be scanned or contain image-only pages."
            )

        return segments

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(
            f"Unable to read PDF file '{path.name}': {exc}"
        ) from exc


def _load_docx(path: Path) -> list[Segment]:
    """Extract paragraphs and tables from DOCX."""

    from docx import Document

    try:
        doc = Document(str(path))

        parts = []

        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text)

        # Extract text from tables too.
        for table in doc.tables:
            for row in table.rows:
                cells = [
                    cell.text.strip()
                    for cell in row.cells
                    if cell.text.strip()
                ]

                if cells:
                    parts.append(" | ".join(cells))

        text = _clean("\n\n".join(parts))

        if not text:
            raise ValueError("No extractable text found in DOCX file.")

        return [Segment(text=text)]

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(
            f"Unable to read DOCX file '{path.name}': {exc}"
        ) from exc


def _load_text(path: Path) -> list[Segment]:
    """Read TXT or Markdown files."""

    try:
        text = path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        cleaned_text = _clean(text)

        if not cleaned_text:
            raise ValueError(
                f"No readable text found in '{path.name}'."
            )

        return [Segment(text=cleaned_text)]

    except ValueError:
        raise

    except OSError as exc:
        raise OSError(
            f"Unable to read text file '{path.name}': {exc}"
        ) from exc


def load_file(path: str | Path) -> list[Segment]:
    """
    Load a supported document and return extracted text segments.

    PDF: one segment per page.
    DOCX: one segment containing paragraphs and table text.
    TXT/MD: one segment containing the document text.
    """

    path = Path(path)

    ext = _validate_file(path)

    log.info("Loading document: %s", path.name)

    if ext == ".pdf":
        segments = _load_pdf(path)

    elif ext == ".docx":
        segments = _load_docx(path)

    else:
        segments = _load_text(path)

    log.info(
        "Successfully extracted %d text segments from %s",
        len(segments),
        path.name,
    )

    return segments
