"""Streamlit user interface for the PDF-based RAG application."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import (
    AVAILABLE_EMBEDDING_MODELS,
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EVAL_K_VALUES,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    UPLOADS_DIR,
    VECTORSTORE_DIR,
    get_gemini_api_key,
    save_gemini_api_key,
)
from src.chunking import chunk_pdf_document
from src.embeddings import EmbeddingError, EmbeddingModel
from src.evaluation import (
    EvaluationCase,
    EvaluationSummary,
    build_sample_eval_cases,
    evaluate_retrieval,
    is_relevant_chunk,
    parse_eval_cases_json,
)
from src.llm import GeminiLLM, LLMError, MissingAPIKeyError
from src.pdf_loader import (
    CorruptedPDFError,
    EncryptedPDFError,
    PDFLoadError,
    ScannedPDFError,
    load_pdf,
    save_uploaded_pdf,
)
from src.retrieval import RetrievalResult, SemanticRetriever
from src.vector_db import VectorDatabaseError, VectorStore

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize Streamlit session state defaults."""
    defaults = {
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "top_k": DEFAULT_TOP_K,
        "use_threshold": True,
        "similarity_threshold": (
            DEFAULT_SIMILARITY_THRESHOLD if DEFAULT_SIMILARITY_THRESHOLD is not None else 0.20
        ),
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "gemini_model": DEFAULT_GEMINI_MODEL,
        "gemini_api_key": "",
        "api_key_notice": "",
        "chat_history": [],
        "eval_cases": [],
        "last_eval_summary": None,
        "active_page": "RAG Chat",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStore:
    """Return a cached persistent ChromaDB VectorStore instance."""
    return VectorStore(
        persist_directory=VECTORSTORE_DIR,
        collection_name=DEFAULT_COLLECTION_NAME,
    )


@st.cache_resource(show_spinner=False)
def get_embedding_model(model_name: str) -> EmbeddingModel:
    """Return a cached local SentenceTransformer embedding model."""
    return EmbeddingModel(model_name=model_name)


def get_effective_gemini_api_key() -> tuple[str | None, str]:
    """Return (api_key, source_label) prioritizing the UI session key over .env."""
    session_key = str(st.session_state.get("gemini_api_key", "")).strip()
    if session_key and session_key != "your_gemini_api_key_here":
        return session_key, "UI Session"
    env_key = get_gemini_api_key()
    if env_key:
        return env_key, ".env"
    return None, "Missing"


def _render_api_key_controls(key_prefix: str) -> None:
    """Render masked Gemini API key input and apply/clear controls."""
    notice = st.session_state.pop("api_key_notice", "")
    if notice:
        st.success(notice)

    with st.form(f"{key_prefix}_api_key_form", clear_on_submit=True):
        entered_key = st.text_input(
            "Enter Gemini API Key",
            type="password",
            placeholder="AIza...",
            help="Stored masked in your browser session; optionally save to local .env.",
        )
        save_to_env = st.checkbox(
            "Save to local .env file",
            value=False,
            help="Persists the key in the git-ignored .env file across restarts.",
        )
        col_apply, col_clear = st.columns(2)
        apply_clicked = col_apply.form_submit_button("Apply Key", type="primary", use_container_width=True)
        clear_clicked = col_clear.form_submit_button("Clear UI Key", use_container_width=True)

        if apply_clicked:
            cleaned = entered_key.strip()
            if not cleaned or cleaned == "your_gemini_api_key_here":
                st.error("Please enter a valid Gemini API key.")
            else:
                st.session_state["gemini_api_key"] = cleaned
                if save_to_env:
                    try:
                        save_gemini_api_key(cleaned)
                        st.session_state["api_key_notice"] = "API key applied and saved to .env."
                    except ValueError as exc:
                        st.error(str(exc))
                        return
                else:
                    st.session_state["api_key_notice"] = "API key applied for this session."
                st.rerun()

        if clear_clicked:
            st.session_state["gemini_api_key"] = ""
            st.session_state["api_key_notice"] = "Cleared UI session API key."
            st.rerun()


def delete_uploaded_files_for_doc(document_id: str) -> int:
    """Remove saved PDF copies from data/uploads matching `document_id`."""
    removed = 0
    if not UPLOADS_DIR.exists():
        return 0
    for pdf_path in UPLOADS_DIR.glob(f"{document_id}_*"):
        if pdf_path.is_file():
            pdf_path.unlink(missing_ok=True)
            removed += 1
    return removed


def render_sidebar(vector_store: VectorStore) -> str:
    """Render sidebar navigation and live knowledge base summary."""
    st.sidebar.title("📄 PDF RAG Assistant")
    st.sidebar.caption("Local Embeddings · ChromaDB · Google Gemini")

    pages = ["RAG Chat", "Upload PDFs", "Document Management", "Evaluation", "Settings"]
    selected_page = st.sidebar.radio(
        "Navigation",
        options=pages,
        index=pages.index(st.session_state["active_page"]),
        key="nav_radio",
    )
    st.session_state["active_page"] = selected_page

    st.sidebar.divider()
    st.sidebar.subheader("Knowledge Base")

    try:
        stats = vector_store.get_stats()
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Documents", stats["total_documents"])
        col2.metric("Chunks", stats["total_chunks"])
    except VectorDatabaseError as exc:
        st.sidebar.error(f"Vector DB error: {exc}")
        stats = {"embedding_models": []}

    st.sidebar.caption(f"**Embedding:** `{st.session_state['embedding_model']}`")
    st.sidebar.caption(f"**Gemini Model:** `{st.session_state['gemini_model']}`")
    st.sidebar.caption(
        f"**Chunking:** `{st.session_state['chunk_size']}` chars "
        f"(overlap `{st.session_state['chunk_overlap']}`)"
    )

    indexed_models = stats.get("embedding_models", [])
    if indexed_models and st.session_state["embedding_model"] not in indexed_models:
        st.sidebar.warning(
            f"Indexed docs use `{indexed_models[0]}`. Switch back or re-index to avoid dimension mismatch."
        )

    st.sidebar.divider()
    effective_key, key_source = get_effective_gemini_api_key()
    if effective_key:
        st.sidebar.success(f"Gemini API Key: Configured ({key_source})")
    else:
        st.sidebar.warning("Gemini API Key: Not Configured")

    with st.sidebar.expander("Configure Gemini API Key", expanded=not bool(effective_key)):
        _render_api_key_controls("sidebar")

    last_eval: EvaluationSummary | None = st.session_state.get("last_eval_summary")
    if last_eval is not None:
        st.sidebar.divider()
        st.sidebar.subheader("Latest Evaluation")
        eval_cols = st.sidebar.columns(len(last_eval.k_values))
        for col, k in zip(eval_cols, last_eval.k_values):
            col.metric(f"Hit Rate @{k}", f"{last_eval.hit_rates[k] * 100:.0f}%")
        st.sidebar.caption(f"MRR: `{last_eval.mrr:.3f}` · Queries: `{last_eval.total_queries}`")

    return selected_page


def render_upload_page(vector_store: VectorStore) -> None:
    """Render the PDF upload and indexing pipeline page."""
    st.header("Upload & Index PDF Documents")
    st.write(
        "Upload one or more text-based PDF files. Each document is extracted page by page, "
        "split into overlapping chunks, embedded locally, and stored persistently in ChromaDB."
    )

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Chunk Size", f"{st.session_state['chunk_size']} chars")
    col_b.metric("Chunk Overlap", f"{st.session_state['chunk_overlap']} chars")
    col_c.metric("Embedding Model", st.session_state["embedding_model"].split("/")[-1])

    uploaded_files = st.file_uploader(
        "Choose PDF file(s)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF documents to extract and index.",
    )

    if not uploaded_files:
        st.info("Select one or more PDF files above to begin.")
        return

    if st.button("Process & Index PDFs", type="primary", use_container_width=False):
        try:
            with st.spinner(f"Loading embedding model `{st.session_state['embedding_model']}`..."):
                embedder = get_embedding_model(st.session_state["embedding_model"])
                embed_dim = embedder.embedding_dimension
        except EmbeddingError as exc:
            st.error(f"Could not initialize embedding model: {exc}")
            return

        total_files = len(uploaded_files)
        overall_progress = st.progress(0, text="Starting PDF processing...")

        for idx, uploaded_file in enumerate(uploaded_files):
            file_label = Path(uploaded_file.name).name
            with st.status(f"Processing `{file_label}` ({idx + 1}/{total_files})...", expanded=True) as status:
                try:
                    raw_bytes = uploaded_file.getvalue()

                    st.write("1/4 Extracting text page by page with PyMuPDF...")
                    pdf_doc = load_pdf(raw_bytes, document_name=file_label)

                    if vector_store.document_exists(pdf_doc.document_id):
                        status.update(
                            label=f"Skipped `{file_label}` (already indexed)",
                            state="complete",
                        )
                        st.info(
                            f"`{file_label}` (ID: `{pdf_doc.document_id}`) is already stored in ChromaDB. "
                            "Duplicate insertion was skipped."
                        )
                        overall_progress.progress((idx + 1) / total_files)
                        continue

                    st.write("2/4 Splitting pages into overlapping chunks...")
                    chunk_result = chunk_pdf_document(
                        pdf_doc,
                        chunk_size=st.session_state["chunk_size"],
                        chunk_overlap=st.session_state["chunk_overlap"],
                    )

                    if chunk_result.total_chunks == 0:
                        status.update(label=f"No text chunks found in `{file_label}`", state="error")
                        st.warning(f"`{file_label}` yielded 0 non-empty chunks.")
                        overall_progress.progress((idx + 1) / total_files)
                        continue

                    st.write(
                        f"3/4 Generating {chunk_result.total_chunks} local embeddings "
                        f"(dim={embed_dim})..."
                    )
                    texts = [c.text for c in chunk_result.chunks]
                    vectors = embedder.embed_texts(texts)

                    st.write("4/4 Saving file copy and storing vectors in ChromaDB...")
                    save_uploaded_pdf(raw_bytes, file_label, uploads_dir=UPLOADS_DIR)
                    inserted_count, skipped = vector_store.add_chunks(
                        chunks=chunk_result.chunks,
                        embeddings=vectors,
                        embedding_model=embedder.model_name,
                    )

                    if skipped:
                        status.update(label=f"Skipped duplicate `{file_label}`", state="complete")
                        st.info(f"`{file_label}` was already present in ChromaDB.")
                    else:
                        status.update(label=f"Indexed `{file_label}` successfully", state="complete")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Pages", pdf_doc.total_pages)
                        m2.metric("Characters", f"{chunk_result.total_extracted_chars:,}")
                        m3.metric("Chunks Stored", inserted_count)
                        m4.metric("Embedding Dim", embed_dim)
                        if pdf_doc.empty_pages:
                            st.caption(
                                f"Note: Empty pages skipped: {', '.join(map(str, pdf_doc.empty_pages))}"
                            )

                except ScannedPDFError as exc:
                    status.update(label=f"OCR needed for `{file_label}`", state="error")
                    st.warning(str(exc))
                except EncryptedPDFError as exc:
                    status.update(label=f"Password-protected PDF: `{file_label}`", state="error")
                    st.error(str(exc))
                except (CorruptedPDFError, PDFLoadError) as exc:
                    status.update(label=f"Failed to read `{file_label}`", state="error")
                    st.error(str(exc))
                except (EmbeddingError, VectorDatabaseError, ValueError) as exc:
                    status.update(label=f"Pipeline error for `{file_label}`", state="error")
                    st.error(str(exc))

            overall_progress.progress(
                (idx + 1) / total_files,
                text=f"Processed {idx + 1} of {total_files} file(s)",
            )

        st.success("Finished processing uploaded file(s).")


def render_management_page(vector_store: VectorStore) -> None:
    """Render the stored document management dashboard."""
    st.header("Document Management")
    st.write("Inspect all PDFs indexed in ChromaDB and delete documents you no longer need.")

    try:
        docs = vector_store.list_documents()
        stats = vector_store.get_stats()
    except VectorDatabaseError as exc:
        st.error(f"Could not load documents from ChromaDB: {exc}")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Stored Documents", stats["total_documents"])
    c2.metric("Total Chunks", stats["total_chunks"])
    c3.metric("Total Pages", sum(d.total_pages for d in docs))

    st.caption(f"ChromaDB directory: `{stats['persist_directory']}` | Collection: `{stats['collection_name']}`")
    st.divider()

    if not docs:
        st.info("No PDF documents are currently stored. Go to **Upload PDFs** to index a document.")
        return

    for doc in docs:
        with st.container(border=True):
            col_info, col_pages, col_chunks, col_action = st.columns([4, 1.5, 1.5, 1.5])
            with col_info:
                st.subheader(doc.document_name)
                st.caption(f"Document ID: `{doc.document_id}` · Embedding: `{doc.embedding_model}`")
            with col_pages:
                st.metric("Pages", doc.total_pages)
            with col_chunks:
                st.metric("Chunks", doc.chunk_count)
            with col_action:
                st.write("")
                if st.button(
                    "Delete",
                    key=f"delete_{doc.document_id}",
                    type="secondary",
                    use_container_width=True,
                ):
                    try:
                        deleted_chunks = vector_store.delete_document(doc.document_id)
                        delete_uploaded_files_for_doc(doc.document_id)
                        st.success(
                            f"Deleted `{doc.document_name}` ({deleted_chunks} chunks removed)."
                        )
                        st.rerun()
                    except VectorDatabaseError as exc:
                        st.error(f"Failed to delete `{doc.document_name}`: {exc}")


def _render_retrieved_context(chunks: list[dict]) -> None:
    """Render expandable retrieved context chunks and page citations."""
    if not chunks:
        return

    with st.expander(f"Inspect Retrieved Context ({len(chunks)} chunk(s))", expanded=False):
        for idx, chunk in enumerate(chunks, start=1):
            st.markdown(
                f"**Chunk {idx}** — `{chunk['document_name']}` · "
                f"**Page {chunk['page_number']}** · "
                f"Similarity: `{chunk['similarity']:.3f}` · "
                f"Distance: `{chunk['distance']:.3f}`"
            )
            st.text(chunk["text"])
            if idx < len(chunks):
                st.divider()


def render_chat_page(vector_store: VectorStore) -> None:
    """Render the interactive RAG Q&A chat interface."""
    st.header("RAG Chat")

    try:
        docs = vector_store.list_documents()
    except VectorDatabaseError as exc:
        st.error(f"Could not connect to ChromaDB: {exc}")
        return

    if not docs:
        st.info(
            "Your knowledge base is currently empty. Upload at least one PDF in **Upload PDFs** "
            "before asking questions."
        )
        return

    top_col1, top_col2, top_col3 = st.columns([3, 1.1, 1.1])
    with top_col1:
        doc_options = {"All Uploaded Documents": None}
        for d in docs:
            doc_options[f"{d.document_name} ({d.total_pages}p, {d.chunk_count} chunks)"] = d.document_id
        selected_doc_label = st.selectbox("Scope Search To", options=list(doc_options.keys()))
        selected_doc_id = doc_options[selected_doc_label]
    with top_col2:
        st.write("")
        st.write("")
        with st.popover("🔑 API Key", use_container_width=True):
            _render_api_key_controls("chat_popover")
    with top_col3:
        st.write("")
        st.write("")
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

    effective_key, _ = get_effective_gemini_api_key()
    if not effective_key:
        st.warning(
            "Gemini API key is not configured. Enter your key below, via **🔑 API Key**, "
            "or in the sidebar to enable answer generation."
        )
        with st.container(border=True):
            _render_api_key_controls("chat_inline")

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                refs = ", ".join(
                    f"`{s['document_name']}` (p. {s['page_number']})" for s in msg["sources"]
                )
                st.caption(f"**Sources:** {refs}")
            if msg.get("chunks"):
                _render_retrieved_context(msg["chunks"])

    prompt = st.chat_input("Ask a question about your uploaded PDF documents...")
    if not prompt:
        return

    st.session_state["chat_history"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        threshold = (
            st.session_state["similarity_threshold"]
            if st.session_state["use_threshold"]
            else None
        )

        try:
            with st.spinner("Searching documents and generating answer..."):
                embedder = get_embedding_model(st.session_state["embedding_model"])
                retriever = SemanticRetriever(
                    vector_store=vector_store,
                    embedding_model=embedder,
                    top_k=st.session_state["top_k"],
                    similarity_threshold=threshold,
                )
                retrieval_result: RetrievalResult = retriever.retrieve(
                    query=prompt,
                    document_id=selected_doc_id,
                )

                serialized_chunks = [
                    {
                        "chunk_id": c.chunk_id,
                        "text": c.text,
                        "document_name": c.document_name,
                        "page_number": c.page_number,
                        "similarity": c.similarity,
                        "distance": c.distance,
                    }
                    for c in retrieval_result.chunks
                ]

                if not retrieval_result.has_results:
                    answer_text = (
                        f"{retrieval_result.message}\n\n"
                        "Try rephrasing your question, increasing `Top K`, or lowering the similarity threshold in **Settings**."
                    )
                    sources_list: list[dict] = []
                else:
                    effective_key, _ = get_effective_gemini_api_key()
                    llm = GeminiLLM(
                        model_name=st.session_state["gemini_model"],
                        api_key=effective_key,
                    )
                    llm_response = llm.generate_answer(
                        question=prompt,
                        retrieved_chunks=retrieval_result.chunks,
                    )
                    answer_text = llm_response.answer
                    sources_list = [
                        {
                            "document_name": s.document_name,
                            "page_number": s.page_number,
                            "similarity": s.similarity,
                        }
                        for s in llm_response.sources
                    ]

            st.markdown(answer_text)
            if sources_list:
                refs = ", ".join(
                    f"`{s['document_name']}` (p. {s['page_number']})" for s in sources_list
                )
                st.caption(f"**Sources:** {refs}")
            if serialized_chunks:
                _render_retrieved_context(serialized_chunks)

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources_list,
                    "chunks": serialized_chunks,
                }
            )

        except MissingAPIKeyError as exc:
            error_msg = str(exc)
            st.error(error_msg)
            if "serialized_chunks" in locals() and serialized_chunks:
                _render_retrieved_context(serialized_chunks)
            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": f"⚠️ {error_msg}",
                    "chunks": locals().get("serialized_chunks", []),
                }
            )
        except (EmbeddingError, VectorDatabaseError, LLMError, ValueError) as exc:
            error_msg = f"Error processing your request: {exc}"
            st.error(error_msg)
            st.session_state["chat_history"].append(
                {"role": "assistant", "content": error_msg}
            )


def _parse_int_list(raw: str) -> list[int]:
    """Parse a comma-separated list of positive page numbers."""
    pages: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        val = int(cleaned)
        if val <= 0:
            raise ValueError("Page numbers must be positive integers.")
        pages.append(val)
    return pages


def render_evaluation_page(vector_store: VectorStore) -> None:
    """Render retrieval evaluation dashboard with Hit Rate@3, Hit Rate@5, and MRR."""
    st.header("Retrieval Evaluation (Hit Rate @3 / @5)")
    st.write(
        "Measure how accurately semantic search retrieves the right document, page, or keywords "
        "within the **top 3** (`Hit Rate @3`) and **top 5** (`Hit Rate @5`) results."
    )

    try:
        docs = vector_store.list_documents()
    except VectorDatabaseError as exc:
        st.error(f"Could not load documents from ChromaDB: {exc}")
        return

    if not docs:
        st.info(
            "Your knowledge base is empty. Upload at least one PDF in **Upload PDFs** "
            "before running retrieval evaluation."
        )
        return

    cfg_col1, cfg_col2, cfg_col3 = st.columns([2, 2, 2])
    with cfg_col1:
        k_mode = st.selectbox(
            "Evaluation Cutoffs (K)",
            options=["Both @3 and @5 (Recommended)", "Hit Rate @3 only", "Hit Rate @5 only"],
            index=0,
        )
        if k_mode == "Hit Rate @3 only":
            k_values = (3,)
        elif k_mode == "Hit Rate @5 only":
            k_values = (5,)
        else:
            k_values = DEFAULT_EVAL_K_VALUES

    with cfg_col2:
        doc_options = {"All Uploaded Documents": None}
        for d in docs:
            doc_options[f"{d.document_name} ({d.total_pages}p)"] = d.document_id
        scope_label = st.selectbox("Document Scope", options=list(doc_options.keys()))
        scoped_doc_id = doc_options[scope_label]

    with cfg_col3:
        apply_threshold = st.checkbox(
            "Apply similarity threshold from Settings",
            value=False,
            help="Leave unchecked to evaluate pure Top-K ranking regardless of threshold.",
        )
        eval_threshold = (
            st.session_state["similarity_threshold"]
            if (apply_threshold and st.session_state["use_threshold"])
            else None
        )

    st.divider()
    st.subheader("1. Evaluation Test Cases")

    btn_col1, btn_col2, btn_col3 = st.columns([2, 2, 1])
    with btn_col1:
        if st.button("Auto-Generate Sample Cases from Indexed PDFs", use_container_width=True):
            try:
                sample_cases = build_sample_eval_cases(
                    vector_store=vector_store,
                    max_cases=5,
                    document_id=scoped_doc_id,
                )
                if not sample_cases:
                    st.warning("Could not extract sample test cases from stored chunks.")
                else:
                    st.session_state["eval_cases"] = sample_cases
                    st.success(f"Loaded {len(sample_cases)} sample evaluation case(s).")
            except VectorDatabaseError as exc:
                st.error(f"Failed to sample chunks: {exc}")

    with btn_col2:
        with st.popover("Import Cases from JSON", use_container_width=True):
            example_json = (
                '[\n'
                '  {\n'
                f'    "query": "What is the main topic of {docs[0].document_name}?",\n'
                f'    "expected_document": "{docs[0].document_name}",\n'
                '    "expected_pages": [1],\n'
                '    "expected_keywords": ["topic"]\n'
                '  }\n'
                ']'
            )
            raw_json = st.text_area("Paste JSON array of test cases", value=example_json, height=180)
            if st.button("Load JSON Cases", type="primary"):
                try:
                    parsed = parse_eval_cases_json(raw_json)
                    st.session_state["eval_cases"].extend(parsed)
                    st.success(f"Added {len(parsed)} evaluation case(s).")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with btn_col3:
        if st.button("Clear All", use_container_width=True):
            st.session_state["eval_cases"] = []
            st.session_state["last_eval_summary"] = None
            st.rerun()

    with st.expander("Add a Custom Evaluation Case", expanded=not bool(st.session_state["eval_cases"])):
        with st.form("add_eval_case_form", clear_on_submit=True):
            q_input = st.text_input(
                "Test Question",
                placeholder="e.g., What is the event schedule or main objective?",
            )
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                doc_names = ["(Any Document)"] + [d.document_name for d in docs]
                exp_doc = st.selectbox("Expected Document", options=doc_names)
            with f_col2:
                exp_pages_raw = st.text_input(
                    "Expected Page Number(s)",
                    placeholder="e.g., 1, 2",
                    help="Optional comma-separated 1-based page numbers.",
                )
            with f_col3:
                exp_keywords_raw = st.text_input(
                    "Expected Keyword(s)",
                    placeholder="e.g., schedule, registration",
                    help="Optional comma-separated terms expected in the retrieved chunk.",
                )

            if st.form_submit_button("Add Test Case", type="primary"):
                try:
                    pages_list = _parse_int_list(exp_pages_raw)
                    keywords_list = [k.strip() for k in exp_keywords_raw.split(",") if k.strip()]
                    new_case = EvaluationCase(
                        query=q_input.strip(),
                        expected_document=None if exp_doc == "(Any Document)" else exp_doc,
                        expected_pages=pages_list,
                        expected_keywords=keywords_list,
                    )
                    if not new_case.query:
                        st.error("Please enter a test question.")
                    elif not new_case.has_criteria():
                        st.error("Specify at least one expected document, page number, or keyword.")
                    else:
                        st.session_state["eval_cases"].append(new_case)
                        st.success("Evaluation case added.")
                        st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    cases: list[EvaluationCase] = st.session_state["eval_cases"]
    if cases:
        st.caption(f"Queued evaluation cases: **{len(cases)}**")
        for idx, case in enumerate(cases):
            c_left, c_right = st.columns([6, 1])
            with c_left:
                st.markdown(f"**{idx + 1}.** {case.query}  \n`{case.describe_expected()}`")
            with c_right:
                if st.button("Remove", key=f"rm_eval_{idx}", use_container_width=True):
                    st.session_state["eval_cases"].pop(idx)
                    st.rerun()
    else:
        st.info("Add a custom evaluation case above or click **Auto-Generate Sample Cases** to begin.")
        return

    st.divider()
    if st.button("Run Retrieval Evaluation", type="primary"):
        try:
            with st.spinner("Embedding test queries and computing Hit Rate metrics..."):
                embedder = get_embedding_model(st.session_state["embedding_model"])
                retriever = SemanticRetriever(
                    vector_store=vector_store,
                    embedding_model=embedder,
                    top_k=max(k_values),
                    similarity_threshold=eval_threshold,
                )
                summary = evaluate_retrieval(
                    retriever=retriever,
                    cases=cases,
                    k_values=k_values,
                    similarity_threshold=eval_threshold,
                    document_id=scoped_doc_id,
                )
                st.session_state["last_eval_summary"] = summary
        except (EmbeddingError, VectorDatabaseError, ValueError) as exc:
            st.error(f"Evaluation failed: {exc}")
            return

    summary: EvaluationSummary | None = st.session_state.get("last_eval_summary")
    if summary is None:
        return

    st.subheader("2. Evaluation Results")
    metric_cols = st.columns(len(summary.k_values) + 2)
    for col, k in zip(metric_cols, summary.k_values):
        pct = summary.hit_rates[k] * 100
        hits = summary.hit_counts[k]
        col.metric(f"Hit Rate @{k}", f"{pct:.1f}%", delta=f"{hits}/{summary.total_queries} hits")
    metric_cols[-2].metric("MRR", f"{summary.mrr:.3f}")
    metric_cols[-1].metric("Total Queries", summary.total_queries)

    chart_data = {
        f"Hit Rate @{k} (%)": round(summary.hit_rates[k] * 100, 1)
        for k in summary.k_values
    }
    st.bar_chart(chart_data, height=220)

    table_rows = []
    for idx, res in enumerate(summary.results, start=1):
        row: dict[str, object] = {
            "#": idx,
            "Query": res.query,
        }
        for k in summary.k_values:
            row[f"Hit @{k}"] = "Hit" if res.hit_at_k.get(k) else "Miss"
        row["First Hit Rank"] = res.first_hit_rank if res.first_hit_rank is not None else "Miss"
        row["Top Similarity"] = (
            round(res.top_similarity, 3) if res.top_similarity is not None else "-"
        )
        row["Matched Source"] = res.matched_source or "-"
        table_rows.append(row)

    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    with st.expander("Inspect Rank-by-Rank Retrieved Chunks", expanded=False):
        for idx, (case, res) in enumerate(zip(cases, summary.results), start=1):
            rank_label = f"Rank #{res.first_hit_rank}" if res.first_hit_rank else "Miss"
            st.markdown(f"**Q{idx}: {res.query}** — `{rank_label}` | Expected: `{res.expected_summary}`")
            if not res.retrieved_chunks:
                st.caption("No chunks retrieved.")
            else:
                for rank, chunk in enumerate(res.retrieved_chunks, start=1):
                    matched = is_relevant_chunk(chunk, case)
                    badge = "✅ MATCH" if matched else "—"
                    st.caption(
                        f"Rank {rank} [{badge}] · `{chunk.document_name}` (p. {chunk.page_number}) "
                        f"· Similarity: `{chunk.similarity:.3f}`"
                    )
                    st.text(chunk.text[:300] + ("..." if len(chunk.text) > 300 else ""))
            if idx < len(summary.results):
                st.divider()


def render_settings_page() -> None:
    """Render pipeline configuration settings."""
    st.header("Settings")
    st.write("Adjust API credentials, chunking, retrieval, local embedding, and Gemini LLM parameters.")

    effective_key, key_source = get_effective_gemini_api_key()
    with st.container(border=True):
        st.subheader("Gemini API Key")
        if effective_key:
            st.success(f"Active key source: **{key_source}**")
        else:
            st.warning("No Gemini API key configured yet. Paste your key below.")
        _render_api_key_controls("settings")

    st.divider()
    with st.form("settings_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Chunking")
            chunk_size = st.number_input(
                "Chunk Size (characters)",
                min_value=100,
                max_value=4000,
                value=int(st.session_state["chunk_size"]),
                step=50,
            )
            chunk_overlap = st.number_input(
                "Chunk Overlap (characters)",
                min_value=0,
                max_value=2000,
                value=int(st.session_state["chunk_overlap"]),
                step=25,
            )

            st.subheader("Retrieval")
            top_k = st.slider(
                "Top K Retrieved Chunks",
                min_value=1,
                max_value=20,
                value=int(st.session_state["top_k"]),
            )
            use_threshold = st.checkbox(
                "Enable Minimum Similarity Threshold",
                value=bool(st.session_state["use_threshold"]),
            )
            similarity_threshold = st.slider(
                "Minimum Cosine Similarity",
                min_value=0.0,
                max_value=0.95,
                value=float(st.session_state["similarity_threshold"]),
                step=0.05,
                disabled=not use_threshold,
            )

        with col2:
            st.subheader("Models")
            current_emb = st.session_state["embedding_model"]
            emb_options = list(AVAILABLE_EMBEDDING_MODELS)
            if current_emb not in emb_options:
                emb_options.insert(0, current_emb)
            selected_emb = st.selectbox(
                "Local Embedding Model (Sentence Transformers)",
                options=emb_options,
                index=emb_options.index(current_emb),
            )
            custom_emb = st.text_input(
                "Or specify a custom Hugging Face / Sentence-Transformers model",
                value="",
                placeholder="Leave blank to use selection above",
            )

            current_llm = st.session_state["gemini_model"]
            llm_options = list(AVAILABLE_GEMINI_MODELS)
            if current_llm not in llm_options:
                llm_options.insert(0, current_llm)
            selected_llm = st.selectbox(
                "Google Gemini Model",
                options=llm_options,
                index=llm_options.index(current_llm),
            )
            custom_llm = st.text_input(
                "Or specify a custom Gemini model ID",
                value="",
                placeholder="Leave blank to use selection above",
            )

        submitted = st.form_submit_button("Save Settings", type="primary")
        if submitted:
            if chunk_overlap >= chunk_size:
                st.error("Chunk overlap must be strictly smaller than chunk size.")
            else:
                st.session_state["chunk_size"] = int(chunk_size)
                st.session_state["chunk_overlap"] = int(chunk_overlap)
                st.session_state["top_k"] = int(top_k)
                st.session_state["use_threshold"] = bool(use_threshold)
                st.session_state["similarity_threshold"] = float(similarity_threshold)
                st.session_state["embedding_model"] = custom_emb.strip() or selected_emb
                st.session_state["gemini_model"] = custom_llm.strip() or selected_llm
                st.success("Settings saved.")

    if st.button("Reset to Default Settings"):
        st.session_state["chunk_size"] = DEFAULT_CHUNK_SIZE
        st.session_state["chunk_overlap"] = DEFAULT_CHUNK_OVERLAP
        st.session_state["top_k"] = DEFAULT_TOP_K
        st.session_state["use_threshold"] = True
        st.session_state["similarity_threshold"] = (
            DEFAULT_SIMILARITY_THRESHOLD if DEFAULT_SIMILARITY_THRESHOLD is not None else 0.20
        )
        st.session_state["embedding_model"] = DEFAULT_EMBEDDING_MODEL
        st.session_state["gemini_model"] = DEFAULT_GEMINI_MODEL
        st.success("Settings restored to defaults.")
        st.rerun()


def main() -> None:
    """Application entry point."""
    init_session_state()
    try:
        vector_store = get_vector_store()
    except VectorDatabaseError as exc:
        st.error(f"Failed to initialize ChromaDB: {exc}")
        return

    page = render_sidebar(vector_store)

    if page == "RAG Chat":
        render_chat_page(vector_store)
    elif page == "Upload PDFs":
        render_upload_page(vector_store)
    elif page == "Document Management":
        render_management_page(vector_store)
    elif page == "Evaluation":
        render_evaluation_page(vector_store)
    elif page == "Settings":
        render_settings_page()


if __name__ == "__main__":
    main()
