# PDF-Based Retrieval-Augmented Generation (RAG) Application

A modular, beginner-friendly **PDF Question-Answering Assistant** built with **PyMuPDF**, **LangChain Text Splitters**, **Sentence Transformers** (local embeddings), **ChromaDB** (persistent vector database), **Google Gemini API**, and **Streamlit**.

---

## 1. What is RAG?

**Retrieval-Augmented Generation (RAG)** is an AI architecture that combines **information retrieval** with **text generation**:

1. Instead of asking an LLM to answer from memory alone (which can hallucinate or miss private files), your documents are indexed into searchable chunks.
2. When a user asks a question, the system retrieves the most relevant chunks from the documents.
3. Those retrieved chunks are sent to the LLM as grounded context, so the answer reflects your actual PDFs and cites exact page numbers.

### End-to-End Data Flow

```text
PDF Upload
   │
   ▼
[1. PDF Text Extraction (PyMuPDF)]
   │  Extracts text page-by-page, preserves page numbers, detects scanned/encrypted PDFs
   ▼
[2. Text Chunking (RecursiveCharacterTextSplitter)]
   │  Splits each page into overlapping chunks (default: 1000 chars, 200 overlap)
   ▼
[3. Local Embeddings (Sentence Transformers)]
   │  Converts chunks into dense numerical vectors (all-MiniLM-L6-v2)
   ▼
[4. Persistent Vector DB (ChromaDB)]
   │  Stores vectors, chunk text, document_id, document_name, and page_number
   ▼
[5. Semantic Retrieval]  ◄─── User Question (embedded with the SAME model)
   │  Finds top-k most similar chunks by cosine similarity
   ▼
[6. Grounded Answer (Google Gemini)]
      Generates a clear answer strictly from the retrieved context + page citations
```

---

## 2. Project Architecture

```text
PDF_RAG/
│
├── data/
│   └── uploads/              # Saved copies of uploaded PDFs
│
├── vectorstore/              # Persistent ChromaDB storage directory
│
├── src/
│   ├── __init__.py           # Package exports
│   ├── pdf_loader.py         # Page-by-page PyMuPDF extraction + validation
│   ├── chunking.py           # RecursiveCharacterTextSplitter with page metadata
│   ├── embeddings.py         # Local Sentence Transformers embedding wrapper
│   ├── vector_db.py          # Persistent ChromaDB CRUD & duplicate prevention
│   ├── retrieval.py          # Semantic similarity search & threshold filtering
│   ├── evaluation.py         # Retrieval evaluation (Hit Rate@3, Hit Rate@5, MRR)
│   └── llm.py                # Google Gemini grounded response generation
│
├── app.py                    # Streamlit dashboard UI
├── config.py                 # Centralized paths, defaults, and .env loading
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
├── .gitignore                # Excludes .env, vectorstore/, uploads/, venvs
└── README.md                 # Documentation
```

---

## 3. What is PDF Text Extraction?

PDFs store layout instructions rather than plain text files. **PDF text extraction** reads the embedded text layer from each page so downstream NLP tools can process it.

In `src/pdf_loader.py`, **PyMuPDF (`fitz`)** iterates over every page (`1..N`):
- Preserves exact **1-based page numbers** (`page_number`) so citations remain accurate.
- Tracks and skips **empty pages** without crashing.
- Detects **password-protected PDFs** and explains that decryption is needed.
- Detects **corrupted files** gracefully.
- Detects **scanned / image-only PDFs** (where pages contain images and near-zero selectable text) and warns the user that **OCR (Optical Character Recognition)** is needed.

---

## 4. What is Chunking?

LLMs and embedding models work best on focused passages rather than entire 200-page books at once. **Chunking** breaks long page text into smaller, semantically coherent pieces.

`src/chunking.py` uses LangChain's `RecursiveCharacterTextSplitter` with default separators `["\n\n", "\n", " ", ""]`:
1. First tries to split on paragraph breaks (`\n\n`).
2. If a paragraph is still larger than `chunk_size` (default **1000 characters**), it splits on single newlines (`\n`).
3. Then on spaces (` `), and finally character-by-character only if necessary.

Splitting happens **per page**, guaranteeing that every `TextChunk` keeps its exact `document_id`, `document_name`, and `page_number`.

---

## 5. Why Do We Use Chunk Overlap?

If you split text strictly every 1000 characters with zero overlap, a sentence or key fact sitting right on the boundary can be cut in half—hurting search recall.

**Chunk overlap** (default **200 characters**) repeats the last 200 characters of chunk *N* at the start of chunk *N+1*.

**Example:**
- Chunk 1: characters `0 – 1000`
- Chunk 2: characters `800 – 1800` (shares characters `800 – 1000` with Chunk 1)

This preserves context across boundaries so retrieval still finds complete ideas.

---

## 6. What are Embeddings?

An **embedding** is a fixed-length list of floating-point numbers (a vector, such as 384 numbers) that captures the *meaning* of a piece of text.

Texts with similar meanings map to vectors that point in similar directions—even if they use different words (for example, *"refund policy"* and *"how to get my money back"*).

---

## 7. How Does Sentence Transformers Work?

**Sentence Transformers** runs pretrained transformer models locally on your CPU/GPU to turn sentences or paragraphs into dense semantic vectors:
- Default model: `sentence-transformers/all-MiniLM-L6-v2` (fast, lightweight, 384-dimensional vectors).
- Downloads automatically from Hugging Face on first use and caches locally.
- Runs **100% locally**—no paid embedding API key or per-token embedding cost.
- Produces normalized vectors (`normalize_embeddings=True`) in batches for speed.

> **Important:** The **same embedding model** must be used both when indexing PDF chunks and when embedding user questions, so both vectors live in the same semantic space.

---

## 8. What is a Vector Database?

A traditional database searches for exact values or keywords (`WHERE title = ...`). A **vector database** is built to store millions of high-dimensional embedding vectors alongside metadata and quickly find the *nearest neighbors* to a query vector.

---

## 9. How Does ChromaDB Store and Retrieve Vectors?

In `src/vector_db.py`, **ChromaDB** (`chromadb.PersistentClient`) persists data to disk inside `vectorstore/`:
- Each stored record contains:
  - `id`: Unique chunk ID (`{document_id}_p{page}_c{chunk_idx}`)
  - `document`: Original chunk text
  - `embedding`: 384-dim numerical vector
  - `metadata`: `document_id`, `document_name`, `page_number`, `total_pages`, `chunk_index`, `char_count`, `embedding_model`
- Duplicate uploads are prevented by computing a SHA-256 content hash (`document_id`) and checking ChromaDB before inserting.
- Deleting a document removes all records matching its `document_id`.
- Because `PersistentClient` writes to `vectorstore/`, your indexed PDFs survive app restarts.

---

## 10. What is Semantic Similarity Search?

When you ask a question, `src/retrieval.py`:
1. Converts your question into a vector using the same `EmbeddingModel`.
2. Queries ChromaDB using **cosine distance** (`hnsw:space = "cosine"`).
3. Converts distance to similarity: `similarity = 1.0 - distance` (ranging from `0.0` to `1.0` for normalized vectors).
4. Returns the top `k` chunks (default `5`) and filters out low-relevance matches below an optional `similarity_threshold`.

---

## 11. How Does Gemini Generate Answers from Retrieved Context?

In `src/llm.py`, the retrieved chunks are formatted with explicit source headers (`[Source 1] Document: guide.pdf | Page: 3`) and passed to **Google Gemini** (`google-genai` SDK) with a strict system prompt:
- Answer accurately using **only** the supplied context.
- Prefer simple, clear explanations.
- State clearly when the information is **not present** in the uploaded PDFs.
- Never fabricate facts or page citations.

If retrieval returns zero chunks above the similarity threshold, the app short-circuits and tells the user directly rather than calling Gemini with empty context.

---

## 12. Installation Instructions

### Prerequisites
- Python **3.11+**
- A Google Gemini API key (for answer generation)

### Setup Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 13. Environment Setup

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and set your Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   ```
   *(Alternatively, you can paste your Gemini API key directly inside the Streamlit UI using **Configure Gemini API Key** in the sidebar or on the **Settings** page—either for the current browser session or saved to `.env`.)*

Never commit `.env` to version control (it is already listed in `.gitignore`).

---

## 14. How to Run the Project

Start the Streamlit web application:

```bash
streamlit run app.py
```

Then open the local URL printed in your terminal (typically `http://localhost:8501`).

### Quick Usage Walkthrough
1. Open **Upload PDFs** in the sidebar and upload one or more PDF files.
2. Click **Process & Index PDFs** and watch the progress indicator.
3. Switch to **RAG Chat** and ask a question (e.g., *"What are the main safety guidelines?"*).
4. Expand **Inspect Retrieved Context** beneath any answer to verify the exact chunks, similarity scores, and PDF page numbers.
5. Use **Document Management** to inspect page/chunk counts or delete a PDF and its vectors.
6. Use **Evaluation** to run **Hit Rate@3**, **Hit Rate@5**, and **MRR (Mean Reciprocal Rank)** benchmarks against custom or auto-generated test queries and inspect rank-by-rank retrieval hits.
7. Use **Settings** to tune `chunk_size`, `chunk_overlap`, `top_k`, similarity threshold, embedding model, or Gemini model.

### Retrieval Evaluation Metrics (`src/evaluation.py`)
- **Hit Rate@3**: Fraction of test queries where a relevant chunk (matching expected document, page number, and/or keywords) appears in the **top 3** retrieved results.
- **Hit Rate@5**: Fraction of test queries where a relevant chunk appears in the **top 5** retrieved results.
- **MRR (Mean Reciprocal Rank)**: Average of $1 / \text{rank}$ for the first relevant chunk (higher means relevant passages appear closer to rank 1).

---

## 15. Troubleshooting

- **"GEMINI_API_KEY is not configured"**:
  Ensure `.env` exists in the project root and contains a valid `GEMINI_API_KEY=...` (not the placeholder string). Restart Streamlit after editing `.env`.
- **"appears to be a scanned or image-only PDF"**:
  PyMuPDF only extracts embedded text layers. Run an OCR tool (such as `ocrmypdf` or Tesseract) on the PDF before uploading.
- **Slow first run when uploading or querying**:
  The first run downloads `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) from Hugging Face and caches it locally. Subsequent runs are much faster.
- **Embedding dimension mismatch error**:
  If you change the embedding model in **Settings**, previously indexed documents in `vectorstore/` still have vectors from the old model. Delete old documents in **Document Management** and re-upload them with the new model.
- **"No relevant information matching your similarity threshold was found"**:
  Lower the **Minimum Cosine Similarity** threshold (or disable it) in **Settings**, or increase **Top K**.
