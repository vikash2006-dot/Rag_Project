"""Retrieval evaluation module supporting Hit Rate@K (e.g., @3 and @5) and MRR."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterable

from config import DEFAULT_EVAL_K_VALUES
from src.retrieval import RetrievedChunk, SemanticRetriever
from src.vector_db import VectorStore


@dataclass
class EvaluationCase:
    """Ground-truth evaluation query and expected retrieval criteria."""

    query: str
    expected_document: str | None = None
    expected_pages: list[int] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)

    def has_criteria(self) -> bool:
        """Return True if at least one relevance criterion is defined."""
        return bool(
            (self.expected_document and self.expected_document.strip())
            or self.expected_pages
            or any(kw.strip() for kw in self.expected_keywords)
        )

    def describe_expected(self) -> str:
        """Return a human-readable summary of expected match rules."""
        parts: list[str] = []
        if self.expected_document and self.expected_document.strip():
            parts.append(f"Doc: {self.expected_document.strip()}")
        if self.expected_pages:
            pages_str = ", ".join(str(p) for p in self.expected_pages)
            parts.append(f"Pages: [{pages_str}]")
        kws = [kw.strip() for kw in self.expected_keywords if kw.strip()]
        if kws:
            parts.append(f"Keywords: {', '.join(kws)}")
        return " | ".join(parts) if parts else "No criteria"


@dataclass
class QueryEvaluationResult:
    """Evaluation outcome for a single test query."""

    query: str
    expected_summary: str
    hit_at_k: dict[int, bool]
    first_hit_rank: int | None
    reciprocal_rank: float
    top_similarity: float | None
    matched_source: str | None
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)


@dataclass
class EvaluationSummary:
    """Aggregated retrieval metrics across a suite of evaluation cases."""

    total_queries: int
    k_values: list[int]
    hit_rates: dict[int, float]
    hit_counts: dict[int, int]
    mrr: float
    results: list[QueryEvaluationResult] = field(default_factory=list)


def is_relevant_chunk(chunk: RetrievedChunk, case: EvaluationCase) -> bool:
    """Check whether a retrieved chunk satisfies all defined ground-truth criteria."""
    if not case.has_criteria():
        return False

    if case.expected_document and case.expected_document.strip():
        if chunk.document_name.strip().lower() != case.expected_document.strip().lower():
            return False

    if case.expected_pages:
        if chunk.page_number not in case.expected_pages:
            return False

    clean_keywords = [kw.strip().lower() for kw in case.expected_keywords if kw.strip()]
    if clean_keywords:
        chunk_text_lower = chunk.text.lower()
        if not any(kw in chunk_text_lower for kw in clean_keywords):
            return False

    return True


def evaluate_retrieval(
    retriever: SemanticRetriever,
    cases: list[EvaluationCase],
    k_values: Iterable[int] = DEFAULT_EVAL_K_VALUES,
    similarity_threshold: float | None = None,
    document_id: str | None = None,
) -> EvaluationSummary:
    """Evaluate semantic retrieval using Hit Rate@K (default @3 and @5) and MRR."""
    if not cases:
        raise ValueError("At least one evaluation case is required.")

    normalized_ks = sorted({int(k) for k in k_values if int(k) > 0})
    if not normalized_ks:
        raise ValueError("k_values must contain at least one positive integer (e.g., 3, 5).")

    max_k = max(normalized_ks)
    query_results: list[QueryEvaluationResult] = []
    hit_counts: dict[int, int] = {k: 0 for k in normalized_ks}
    reciprocal_ranks: list[float] = []

    for idx, case in enumerate(cases, start=1):
        cleaned_query = (case.query or "").strip()
        if not cleaned_query:
            raise ValueError(f"Evaluation case #{idx} has an empty query.")
        if not case.has_criteria():
            raise ValueError(
                f"Evaluation case #{idx} ('{cleaned_query}') must specify at least one "
                "expected document, page number, or keyword."
            )

        retrieval_res = retriever.retrieve(
            query=cleaned_query,
            top_k=max_k,
            similarity_threshold=similarity_threshold,
            document_id=document_id,
        )
        chunks = retrieval_res.chunks

        first_hit_rank: int | None = None
        matched_source: str | None = None
        for rank, chunk in enumerate(chunks, start=1):
            if is_relevant_chunk(chunk, case):
                first_hit_rank = rank
                matched_source = f"{chunk.document_name} (p. {chunk.page_number})"
                break

        hit_at_k: dict[int, bool] = {}
        for k in normalized_ks:
            is_hit = first_hit_rank is not None and first_hit_rank <= k
            hit_at_k[k] = is_hit
            if is_hit:
                hit_counts[k] += 1

        rr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
        reciprocal_ranks.append(rr)

        top_similarity = chunks[0].similarity if chunks else None
        query_results.append(
            QueryEvaluationResult(
                query=cleaned_query,
                expected_summary=case.describe_expected(),
                hit_at_k=hit_at_k,
                first_hit_rank=first_hit_rank,
                reciprocal_rank=rr,
                top_similarity=top_similarity,
                matched_source=matched_source,
                retrieved_chunks=chunks,
            )
        )

    total = len(cases)
    hit_rates = {k: hit_counts[k] / total for k in normalized_ks}
    mrr = sum(reciprocal_ranks) / total

    return EvaluationSummary(
        total_queries=total,
        k_values=normalized_ks,
        hit_rates=hit_rates,
        hit_counts=hit_counts,
        mrr=mrr,
        results=query_results,
    )


def build_sample_eval_cases(
    vector_store: VectorStore,
    max_cases: int = 5,
    document_id: str | None = None,
) -> list[EvaluationCase]:
    """Build starter evaluation cases directly from chunks stored in ChromaDB."""
    raw_samples = vector_store.get_sample_chunks(
        limit=max(max_cases * 4, 15),
        document_id=document_id,
    )
    if not raw_samples:
        return []

    cases: list[EvaluationCase] = []
    seen_pages: set[tuple[str, int]] = set()

    for sample in raw_samples:
        meta = sample.get("metadata") or {}
        doc_name = str(meta.get("document_name", "Unknown.pdf"))
        page_num = int(meta.get("page_number", 1))
        text = str(sample.get("text", "")).strip()
        if not text or (doc_name, page_num) in seen_pages:
            continue

        # Pick a clean, non-trivial verbatim snippet as a starter keyword & query
        lines = [ln.strip() for ln in re.split(r"[\n.!?]+", text) if len(ln.strip()) >= 20]
        if not lines:
            continue
        raw_line = re.sub(r"\s+", " ", lines[0]).strip()
        words = raw_line.split()
        if len(words) < 3:
            continue

        topic_phrase = " ".join(words[: min(5, len(words))])
        keyword = " ".join(words[: min(4, len(words))])
        query = f"What does {doc_name} say about {topic_phrase}?"
        cases.append(
            EvaluationCase(
                query=query,
                expected_document=doc_name,
                expected_pages=[page_num],
                expected_keywords=[keyword],
            )
        )
        seen_pages.add((doc_name, page_num))
        if len(cases) >= max_cases:
            break

    return cases


def parse_eval_cases_json(raw_json: str) -> list[EvaluationCase]:
    """Parse a JSON array of evaluation case objects into `EvaluationCase` instances."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON format: {exc}") from exc

    if not isinstance(data, list) or not data:
        raise ValueError("JSON must be a non-empty list of evaluation case objects.")

    parsed: list[EvaluationCase] = []
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Item #{idx} must be a JSON object.")

        query = str(item.get("query", "")).strip()
        expected_doc = item.get("expected_document")
        expected_doc_str = str(expected_doc).strip() if expected_doc else None

        raw_pages = item.get("expected_pages") or []
        if isinstance(raw_pages, int):
            raw_pages = [raw_pages]
        expected_pages = [int(p) for p in raw_pages]

        raw_keywords = item.get("expected_keywords") or []
        if isinstance(raw_keywords, str):
            raw_keywords = [raw_keywords]
        expected_keywords = [str(kw).strip() for kw in raw_keywords if str(kw).strip()]

        case = EvaluationCase(
            query=query,
            expected_document=expected_doc_str,
            expected_pages=expected_pages,
            expected_keywords=expected_keywords,
        )
        if not case.query or not case.has_criteria():
            raise ValueError(
                f"Item #{idx} must include a non-empty 'query' and at least one of "
                "'expected_document', 'expected_pages', or 'expected_keywords'."
            )
        parsed.append(case)

    return parsed
