"""Centralized configuration for the PDF-based RAG application."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv, set_key

# Load environment variables from .env if present
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

# Directory paths
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

# Ensure runtime directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

# PDF extraction defaults
MIN_CHARS_FOR_TEXT_PDF = 25
MIN_AVG_CHARS_PER_PAGE = 10

# Text chunking defaults
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", " ", ""]

# Embedding defaults
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
AVAILABLE_EMBEDDING_MODELS: list[str] = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "BAAI/bge-small-en-v1.5",
]

# Vector database defaults
DEFAULT_COLLECTION_NAME = "pdf_rag_documents"

# Retrieval defaults
DEFAULT_TOP_K = 5
DEFAULT_SIMILARITY_THRESHOLD: float | None = 0.20

# Evaluation defaults
DEFAULT_EVAL_K_VALUES: tuple[int, ...] = (3, 5)

# Gemini LLM defaults
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
AVAILABLE_GEMINI_MODELS: list[str] = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]


def get_gemini_api_key() -> str | None:
    """Return the Gemini API key from environment variables, or None if unset."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    return api_key


def save_gemini_api_key(api_key: str) -> Path:
    """Persist GEMINI_API_KEY to the local .env file and current process env."""
    cleaned = api_key.strip()
    if not cleaned or cleaned == "your_gemini_api_key_here":
        raise ValueError("Please provide a valid non-empty Gemini API key.")

    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        env_path.touch()

    set_key(str(env_path), "GEMINI_API_KEY", cleaned, quote_mode="never")
    os.environ["GEMINI_API_KEY"] = cleaned
    return env_path
