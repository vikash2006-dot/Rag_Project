"""PDF text extraction module using PyMuPDF (fitz)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import pymupdf

from config import MIN_AVG_CHARS_PER_PAGE, MIN_CHARS_FOR_TEXT_PDF, UPLOADS_DIR


class PDFLoadError(Exception):
    """Base exception for PDF loading failures."""


class CorruptedPDFError(PDFLoadError):
    """Raised when a PDF file is unreadable, empty, or corrupted."""


class EncryptedPDFError(PDFLoadError):
    """Raised when a PDF requires a password to open."""


class ScannedPDFError(PDFLoadError):
    """Raised when a PDF contains images/scans without selectable text (OCR needed)."""


@dataclass(frozen=True)
class PageContent:
    """Extracted text and metadata for a single PDF page."""

    page_number: int  # 1-based page number
    text: str
    char_count: int
    has_images: bool = False


@dataclass
class PDFDocument:
    """Structured representation of an extracted PDF document."""

    document_id: str
    document_name: str
    total_pages: int
    pages: list[PageContent] = field(default_factory=list)
    empty_pages: list[int] = field(default_factory=list)
    total_characters: int = 0
    file_path: str | None = None


def compute_document_id(pdf_bytes: bytes) -> str:
    """Compute a deterministic document ID from the PDF's SHA-256 content hash.

    Using a content hash guarantees that uploading the exact same PDF again
    produces the same document_id, enabling reliable duplicate detection.
    """
    return hashlib.sha256(pdf_bytes).hexdigest()[:16]


def save_uploaded_pdf(
    file_bytes: bytes,
    filename: str,
    uploads_dir: Path = UPLOADS_DIR,
) -> Path:
    """Save uploaded PDF bytes safely into the uploads directory."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name or "uploaded_document.pdf"
    doc_id = compute_document_id(file_bytes)
    target_path = uploads_dir / f"{doc_id}_{safe_name}"
    target_path.write_bytes(file_bytes)
    return target_path


def _read_pdf_bytes(source: str | Path | bytes | BinaryIO) -> tuple[bytes, str]:
    """Normalize supported PDF inputs into raw bytes and a display filename."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise PDFLoadError(f"PDF file not found: {path}")
        if not path.is_file():
            raise PDFLoadError(f"Path is not a file: {path}")
        return path.read_bytes(), path.name

    if isinstance(source, bytes):
        if not source:
            raise CorruptedPDFError("The uploaded PDF file is empty (0 bytes).")
        return source, "uploaded_document.pdf"

    # Support Streamlit UploadedFile or any binary stream
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        name = getattr(source, "name", "uploaded_document.pdf")
        if not data:
            raise CorruptedPDFError(f"The uploaded PDF '{name}' is empty (0 bytes).")
        return data, Path(str(name)).name

    raise TypeError(f"Unsupported PDF source type: {type(source).__name__}")


def load_pdf(
    source: str | Path | bytes | BinaryIO,
    document_name: str | None = None,
) -> PDFDocument:
    """Extract text page by page from a PDF document using PyMuPDF.

    Handles:
    - Corrupted or non-PDF files
    - Password-protected / encrypted PDFs
    - Empty pages (tracked in `empty_pages`, excluded from text chunks)
    - Scanned / image-only PDFs (raises ScannedPDFError explaining OCR is needed)
    """
    pdf_bytes, inferred_name = _read_pdf_bytes(source)
    doc_name = Path(document_name).name if document_name else inferred_name
    document_id = compute_document_id(pdf_bytes)
    file_path = str(source) if isinstance(source, (str, Path)) else None

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise CorruptedPDFError(
            f"Could not open '{doc_name}'. The file may be corrupted or not a valid PDF ({exc})."
        ) from exc

    try:
        # Handle encrypted / password-protected PDFs
        if doc.needs_pass or doc.is_encrypted:
            # Attempt empty password in case the PDF only restricts permissions (e.g. printing)
            authenticated = False
            try:
                authenticated = bool(doc.authenticate(""))
            except Exception:
                authenticated = False
            if not authenticated:
                raise EncryptedPDFError(
                    f"'{doc_name}' is password-protected. Please remove the password protection and upload it again."
                )

        total_pages = len(doc)
        if total_pages == 0:
            raise CorruptedPDFError(f"'{doc_name}' contains 0 pages.")

        extracted_pages: list[PageContent] = []
        empty_pages: list[int] = []
        total_characters = 0
        pages_with_images = 0

        for page_idx in range(total_pages):
            page_number = page_idx + 1
            page = doc.load_page(page_idx)
            raw_text = page.get_text("text") or ""
            cleaned_text = raw_text.strip()
            has_images = len(page.get_images(full=False)) > 0
            if has_images:
                pages_with_images += 1

            if not cleaned_text:
                empty_pages.append(page_number)
                continue

            char_count = len(cleaned_text)
            total_characters += char_count
            extracted_pages.append(
                PageContent(
                    page_number=page_number,
                    text=cleaned_text,
                    char_count=char_count,
                    has_images=has_images,
                )
            )

        # Detect scanned / image-based PDFs with little or no extractable text
        avg_chars = total_characters / total_pages
        if total_characters < MIN_CHARS_FOR_TEXT_PDF or avg_chars < MIN_AVG_CHARS_PER_PAGE:
            if pages_with_images > 0 or total_characters == 0:
                raise ScannedPDFError(
                    f"'{doc_name}' appears to be a scanned or image-only PDF "
                    f"({total_pages} page(s), {total_characters} extractable characters). "
                    "Optical Character Recognition (OCR) is required before this PDF can be indexed."
                )

        return PDFDocument(
            document_id=document_id,
            document_name=doc_name,
            total_pages=total_pages,
            pages=extracted_pages,
            empty_pages=empty_pages,
            total_characters=total_characters,
            file_path=file_path,
        )
    finally:
        doc.close()
