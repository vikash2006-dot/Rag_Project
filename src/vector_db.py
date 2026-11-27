"""Persistent ChromaDB vector store for PDF chunks and metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from config import DEFAULT_COLLECTION_NAME, VECTORSTORE_DIR
from src.chunking import TextChunk


class VectorDatabaseError(Exception):
    """Raised when a ChromaDB storage or query operation fails."""


@dataclass(frozen=True)
class StoredDocumentInfo:
    """Summary metadata for a PDF document stored in ChromaDB."""

    document_id: str
    document_name: str
    total_pages: int
    chunk_count: int
    embedding_model: str


class VectorStore:
    """Persistent wrapper over a ChromaDB collection for PDF RAG documents."""

    def __init__(
        self,
        persist_directory: str | Path = VECTORSTORE_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        try:
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorDatabaseError(
                f"Failed to initialize ChromaDB at '{self.persist_directory}': {exc}"
            ) from exc

    def document_exists(self, document_id: str) -> bool:
        """Check whether any chunks for `document_id` are already stored."""
        try:
            result = self._collection.get(
                where={"document_id": document_id},
                limit=1,
                include=[],
            )
            return len(result.get("ids", [])) > 0
        except Exception as exc:
            raise VectorDatabaseError(
                f"Failed to check existence of document '{document_id}': {exc}"
            ) from exc

    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        embedding_model: str,
    ) -> tuple[int, bool]:
        """Insert chunks and their embeddings into ChromaDB.

        Returns:
            (inserted_count, skipped_duplicate)
        """
        if not chunks:
            return 0, False
        if len(chunks) != len(embeddings):
            raise VectorDatabaseError(
                f"Mismatch between chunk count ({len(chunks)}) and embedding count ({len(embeddings)})."
            )

        document_id = chunks[0].document_id
        if self.document_exists(document_id):
            return 0, True

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas: list[dict[str, Any]] = [
            {
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                "page_number": chunk.page_number,
                "total_pages": chunk.total_pages,
                "chunk_index": chunk.chunk_index,
                "char_count": chunk.char_count,
                "embedding_model": embedding_model,
            }
            for chunk in chunks
        ]

        try:
            # Insert in batches to stay well below SQLite/Chroma batch limits on large PDFs
            batch_size = 500
            for start in range(0, len(ids), batch_size):
                end = start + batch_size
                self._collection.add(
                    ids=ids[start:end],
                    documents=documents[start:end],
                    embeddings=embeddings[start:end],
                    metadatas=metadatas[start:end],
                )
            return len(ids), False
        except Exception as exc:
            raise VectorDatabaseError(
                f"Failed to insert chunks for document '{document_id}': {exc}"
            ) from exc

    def list_documents(self) -> list[StoredDocumentInfo]:
        """Return summary metadata for all distinct documents in the collection."""
        try:
            records = self._collection.get(include=["metadatas"])
        except Exception as exc:
            raise VectorDatabaseError(f"Failed to retrieve stored documents: {exc}") from exc

        metadatas = records.get("metadatas") or []
        grouped: dict[str, dict[str, Any]] = {}

        for meta in metadatas:
            if not meta:
                continue
            doc_id = str(meta.get("document_id", "unknown"))
            if doc_id not in grouped:
                grouped[doc_id] = {
                    "document_id": doc_id,
                    "document_name": str(meta.get("document_name", "Unknown.pdf")),
                    "total_pages": int(meta.get("total_pages", 0)),
                    "chunk_count": 0,
                    "embedding_model": str(meta.get("embedding_model", "unknown")),
                }
            grouped[doc_id]["chunk_count"] += 1

        docs = [StoredDocumentInfo(**info) for info in grouped.values()]
        return sorted(docs, key=lambda d: d.document_name.lower())

    def get_stats(self) -> dict[str, Any]:
        """Return high-level collection statistics."""
        docs = self.list_documents()
        total_chunks = sum(d.chunk_count for d in docs)
        embedding_models = sorted({d.embedding_model for d in docs if d.embedding_model != "unknown"})
        return {
            "total_documents": len(docs),
            "total_chunks": total_chunks,
            "collection_name": self.collection_name,
            "persist_directory": str(self.persist_directory),
            "embedding_models": embedding_models,
        }

    def delete_document(self, document_id: str) -> int:
        """Delete all stored chunks and vectors for the specified `document_id`."""
        try:
            existing = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            ids_to_delete = existing.get("ids") or []
            if not ids_to_delete:
                return 0
            self._collection.delete(where={"document_id": document_id})
            return len(ids_to_delete)
        except Exception as exc:
            raise VectorDatabaseError(
                f"Failed to delete document '{document_id}': {exc}"
            ) from exc

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Perform a similarity search against stored chunk vectors."""
        total_count = self._collection.count()
        if total_count == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        n_results = max(1, min(top_k, total_count))
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if document_id:
            query_kwargs["where"] = {"document_id": document_id}

        try:
            return self._collection.query(**query_kwargs)
        except Exception as exc:
            raise VectorDatabaseError(f"ChromaDB query failed: {exc}") from exc

    def get_sample_chunks(
        self,
        limit: int = 20,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to `limit` stored chunks and metadata for inspection or sample evals."""
        try:
            get_kwargs: dict[str, Any] = {
                "limit": max(1, limit),
                "include": ["documents", "metadatas"],
            }
            if document_id:
                get_kwargs["where"] = {"document_id": document_id}
            records = self._collection.get(**get_kwargs)
        except Exception as exc:
            raise VectorDatabaseError(f"Failed to sample stored chunks: {exc}") from exc

        ids = records.get("ids") or []
        docs = records.get("documents") or []
        metas = records.get("metadatas") or []
        samples: list[dict[str, Any]] = []
        for chunk_id, text, meta in zip(ids, docs, metas):
            samples.append(
                {
                    "chunk_id": str(chunk_id),
                    "text": str(text),
                    "metadata": dict(meta or {}),
                }
            )
        return samples
