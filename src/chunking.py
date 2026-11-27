"""Text chunking module using LangChain's RecursiveCharacterTextSplitter."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_SEPARATORS
from src.pdf_loader import PDFDocument


@dataclass(frozen=True)
class TextChunk:
    """Represents a single text chunk with preserved document and page metadata."""

    chunk_id: str
    text: str
    document_id: str
    document_name: str
    page_number: int
    total_pages: int
    chunk_index: int
    char_count: int


@dataclass
class ChunkingResult:
    """Container for generated chunks and extraction/chunking statistics."""

    document_id: str
    document_name: str
    total_pages: int
    total_extracted_chars: int
    total_chunks: int
    chunks: list[TextChunk]


def chunk_pdf_document(
    pdf_doc: PDFDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: list[str] | None = None,
) -> ChunkingResult:
    """Split each page of a PDFDocument into overlapping chunks.

    Splitting page-by-page ensures that every chunk retains an exact
    `page_number` and `document_id` so citations never point to the wrong page.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators if separators is not None else DEFAULT_SEPARATORS,
        length_function=len,
        is_separator_regex=False,
    )

    chunks: list[TextChunk] = []
    global_chunk_index = 0

    for page in pdf_doc.pages:
        if not page.text.strip():
            continue

        page_splits = splitter.split_text(page.text)
        for page_chunk_idx, split_text in enumerate(page_splits):
            cleaned = split_text.strip()
            if not cleaned:
                continue

            chunk_id = f"{pdf_doc.document_id}_p{page.page_number}_c{page_chunk_idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=cleaned,
                    document_id=pdf_doc.document_id,
                    document_name=pdf_doc.document_name,
                    page_number=page.page_number,
                    total_pages=pdf_doc.total_pages,
                    chunk_index=global_chunk_index,
                    char_count=len(cleaned),
                )
            )
            global_chunk_index += 1

    return ChunkingResult(
        document_id=pdf_doc.document_id,
        document_name=pdf_doc.document_name,
        total_pages=pdf_doc.total_pages,
        total_extracted_chars=pdf_doc.total_characters,
        total_chunks=len(chunks),
        chunks=chunks,
    )
