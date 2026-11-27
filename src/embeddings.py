"""Local embedding generation module powered by Sentence Transformers."""

from __future__ import annotations

from threading import Lock
from typing import ClassVar

from sentence_transformers import SentenceTransformer

from config import DEFAULT_EMBEDDING_MODEL


class EmbeddingError(Exception):
    """Raised when embedding model initialization or encoding fails."""


class EmbeddingModel:
    """Wrapper around SentenceTransformer with model caching and batch encoding."""

    _model_cache: ClassVar[dict[str, SentenceTransformer]] = {}
    _cache_lock: ClassVar[Lock] = Lock()

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        if not model_name or not model_name.strip():
            raise EmbeddingError("Embedding model name must be a non-empty string.")
        self.model_name = model_name.strip()
        self._model = self._get_or_load_model(self.model_name)

    @classmethod
    def _get_or_load_model(cls, model_name: str) -> SentenceTransformer:
        """Load and cache a SentenceTransformer model by name."""
        with cls._cache_lock:
            if model_name not in cls._model_cache:
                try:
                    cls._model_cache[model_name] = SentenceTransformer(model_name)
                except Exception as exc:
                    raise EmbeddingError(
                        f"Failed to load embedding model '{model_name}': {exc}"
                    ) from exc
            return cls._model_cache[model_name]

    @property
    def embedding_dimension(self) -> int:
        """Return the dimensionality of embeddings produced by this model."""
        if hasattr(self._model, "get_embedding_dimension"):
            dim = self._model.get_embedding_dimension()
        else:
            dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise EmbeddingError(f"Could not determine embedding dimension for '{self.model_name}'.")
        return int(dim)

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Generate normalized embedding vectors for a batch of text strings."""
        if not texts:
            return []

        cleaned_texts = [t.strip() for t in texts]
        if any(not t for t in cleaned_texts):
            raise EmbeddingError("Cannot generate embeddings for empty text entries.")

        try:
            vectors = self._model.encode(
                cleaned_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return [vec.tolist() for vec in vectors]
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to generate embeddings with '{self.model_name}': {exc}"
            ) from exc

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding vector for a single search query."""
        if not query or not query.strip():
            raise EmbeddingError("Query text cannot be empty.")
        return self.embed_texts([query], batch_size=1)[0]
