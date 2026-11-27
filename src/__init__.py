"""Core modules for the PDF-based Retrieval-Augmented Generation (RAG) pipeline."""

from src.chunking import ChunkingResult, TextChunk, chunk_pdf_document
from src.embeddings import EmbeddingError, EmbeddingModel
from src.evaluation import (
    EvaluationCase,
    EvaluationSummary,
    QueryEvaluationResult,
    build_sample_eval_cases,
    evaluate_retrieval,
    is_relevant_chunk,
    parse_eval_cases_json,
)
from src.llm import GeminiLLM, LLMError, LLMResponse, MissingAPIKeyError
from src.pdf_loader import (
    CorruptedPDFError,
    EncryptedPDFError,
    PDFDocument,
    PDFLoadError,
    PageContent,
    ScannedPDFError,
    load_pdf,
    save_uploaded_pdf,
)
from src.retrieval import RetrievalResult, RetrievedChunk, SemanticRetriever
from src.vector_db import VectorDatabaseError, VectorStore

__all__ = [
    "ChunkingResult",
    "CorruptedPDFError",
    "EmbeddingError",
    "EmbeddingModel",
    "EncryptedPDFError",
    "EvaluationCase",
    "EvaluationSummary",
    "GeminiLLM",
    "LLMError",
    "LLMResponse",
    "MissingAPIKeyError",
    "PDFDocument",
    "PDFLoadError",
    "PageContent",
    "QueryEvaluationResult",
    "RetrievalResult",
    "RetrievedChunk",
    "ScannedPDFError",
    "SemanticRetriever",
    "TextChunk",
    "VectorDatabaseError",
    "VectorStore",
    "build_sample_eval_cases",
    "chunk_pdf_document",
    "evaluate_retrieval",
    "is_relevant_chunk",
    "load_pdf",
    "parse_eval_cases_json",
    "save_uploaded_pdf",
]
