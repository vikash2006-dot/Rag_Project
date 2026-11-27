"""Semantic retrieval module for querying indexed PDF chunks in ChromaDB."""

from __future__ import annotations

from dataclasses import dataclass, field

from config import DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K
from src.embeddings import EmbeddingModel
from src.vector_db import VectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    """A single chunk returned by semantic similarity search."""

    chunk_id: str
    text: str
    document_id: str
    document_name: str
    page_number: int
    distance: float
    similarity: float


@dataclass
class RetrievalResult:
    """Structured result of a semantic retrieval query."""

    query: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    total_candidates: int = 0
    has_results: bool = False
    message: str = ""


class SemanticRetriever:
    """Retrieves relevant PDF chunks using local embeddings and ChromaDB."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float | None = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = ...,  # type: ignore[assignment]
        document_id: str | None = None,
    ) -> RetrievalResult:
        """Embed the user query and retrieve the top-k most relevant chunks."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return RetrievalResult(
                query="",
                chunks=[],
                total_candidates=0,
                has_results=False,
                message="Please enter a non-empty question.",
            )

        effective_top_k = top_k if top_k is not None else self.top_k
        if effective_top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        effective_threshold = (
            self.similarity_threshold
            if similarity_threshold is ...
            else similarity_threshold
        )

        stats = self.vector_store.get_stats()
        if stats["total_chunks"] == 0:
            return RetrievalResult(
                query=cleaned_query,
                chunks=[],
                total_candidates=0,
                has_results=False,
                message="No documents are currently indexed in ChromaDB. Please upload a PDF first.",
            )

        query_embedding = self.embedding_model.embed_query(cleaned_query)
        raw_results = self.vector_store.query(
            query_embedding=query_embedding,
            top_k=effective_top_k,
            document_id=document_id,
        )

        ids_list = (raw_results.get("ids") or [[]])[0]
        docs_list = (raw_results.get("documents") or [[]])[0]
        metas_list = (raw_results.get("metadatas") or [[]])[0]
        dists_list = (raw_results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, meta, distance in zip(ids_list, docs_list, metas_list, dists_list):
            meta = meta or {}
            dist_val = float(distance)
            # Chroma cosine distance = 1 - cosine_similarity
            similarity = max(0.0, min(1.0, 1.0 - dist_val))

            if effective_threshold is not None and similarity < effective_threshold:
                continue

            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(text),
                    document_id=str(meta.get("document_id", "")),
                    document_name=str(meta.get("document_name", "Unknown.pdf")),
                    page_number=int(meta.get("page_number", 0)),
                    distance=dist_val,
                    similarity=similarity,
                )
            )

        if not retrieved:
            return RetrievalResult(
                query=cleaned_query,
                chunks=[],
                total_candidates=len(ids_list),
                has_results=False,
                message=(
                    "No relevant information matching your similarity threshold was found "
                    "in the uploaded documents."
                ),
            )

        return RetrievalResult(
            query=cleaned_query,
            chunks=retrieved,
            total_candidates=len(ids_list),
            has_results=True,
            message=f"Retrieved {len(retrieved)} relevant chunk(s).",
        )
