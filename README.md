# Smart Document Reader

**Live Demo:** https://smart-document-reader-njiukxporjddgs9varuiwy.streamlit.app/


A modular Retrieval-Augmented Generation (RAG) application built with Python, LangChain, FAISS, Streamlit, and the Google Gemini API. Upload PDF or TXT documents, ask context-grounded questions with real-time token streaming, and inspect exact page-level source citations.

---

## Key Features

- **Multi-Document Ingestion & Validation:** Parses PDF (`PyMuPDF`) and TXT files with pre-ingestion validation for empty files, encrypted PDFs, file-size limits, and page caps. Includes a graceful OCR fallback (`pytesseract`) for scanned pages.
- **SHA-256 Disk-Cached Vector Store:** Computes a deterministic SHA-256 fingerprint for uploaded file batches and caches the resulting FAISS index locally (`.cache/faiss_indexes/`), avoiding redundant embedding API calls on repeated uploads.
- **Conversational Query Contextualization:** Rewrites follow-up questions into standalone search queries using recent chat history before querying the vector database.
- **Grounded Generation & Prompt Injection Defense:** Wraps retrieved document chunks in strict `<document_context>` delimiters and enforces grounded responses with expandable document/page citations.
- **Real-Time Streaming & Workspace Controls:** Streams answers word-by-word via Streamlit, supports one-click executive summaries and key takeaways, persists recent queries locally, and exports conversations to Markdown.

---

## Architecture & Project Structure

The codebase separates configuration, document parsing, vector indexing, LLM orchestration, and UI state into independent modules with domain-specific exception handling (`src/exceptions.py`) and structured logging (`src/logger.py`).

```text
smart-document-reader/
├── app.py                   # Streamlit UI layer, session state & streaming handlers
├── requirements.txt         # Project dependencies
├── .gitignore               # Excludes .venv, .env, .cache, logs, and pytest cache
├── LICENSE                  # MIT License
├── src/
│   ├── __init__.py
│   ├── config.py            # Centralized AppConfig dataclass (models, chunking, limits)
│   ├── logger.py            # Console and file-based structured logger
│   ├── exceptions.py        # Custom exceptions for isolated fault handling
│   ├── document_loader.py   # Validation, SHA-256 hashing, text extraction & chunking
│   ├── vector_store.py      # FAISS index creation, disk caching & similarity search
│   └── rag_service.py       # History-aware query rewriting & Gemini streaming chain
└── tests/
    ├── __init__.py
    └── test_pipeline.py     # Offline pytest unit tests
```

### Data Flow

```text
[PDF / TXT Upload]
       │
       ▼
DocumentProcessor ──► Validates size/pages & computes SHA-256 batch hash
       │
       ▼
VectorStoreManager ──► Loads cached FAISS index OR embeds chunks (gemini-embedding-001)
       │
       ▼
RAGService ──────────► Rewrites follow-up query ──► Retrieves Top-K chunks ──► Streams answer (gemini-3.5-flash-lite)
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- A Google Gemini API key from [Google AI Studio](https://google.com)
- *(Optional)* Tesseract OCR binary installed on your system if processing scanned/image-only PDFs

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd smart-document-reader
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     py -m venv .venv
     . .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Create a `.env` file in the root directory and add your Gemini API key:
   ```env
   GOOGLE_API_KEY="your_gemini_api_key_here"
   ```

5. **Run the application:**
   ```bash
   python -m streamlit run app.py
   ```

### Running Automated Tests

The test suite verifies PDF/TXT parsing, edge-case validation, deterministic SHA-256 batch hashing, and citation formatting offline without consuming API quota:

```bash
pytest -v
```

---

## Configuration

All model names, chunking parameters, and safety limits can be adjusted in `src/config.py`:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model used for FAISS vector indexing |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Gemini model used for query rewriting and answer streaming |
| `CHUNK_SIZE` | `1000` | Maximum character length per document chunk |
| `CHUNK_OVERLAP` | `200` | Overlapping characters between consecutive chunks |
| `TOP_K_RESULTS` | `4` | Number of relevant chunks retrieved per query |
| `MAX_FILE_SIZE_MB` | `25` | Maximum allowed file size per upload |
| `MAX_PAGES_PER_DOC` | `150` | Maximum allowed pages per PDF |

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
