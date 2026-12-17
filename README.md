# DocRAG
# DocRAG – Hybrid Search Retrieval-Augmented Generation with ChromaDB

A document-based Retrieval-Augmented Generation (RAG) application that allows users to upload documents, ask questions, retrieve relevant information, and receive answers with citations.

DocRAG combines **BM25 keyword retrieval, vector-based retrieval, and ChromaDB persistent storage** to provide hybrid document search. It also introduces adaptive retrieval, citation faithfulness checking, and retrieval evaluation.

## 🚀 Features

- **Document Upload:** Upload PDF, DOCX, TXT, Markdown, and CSV files.
- **Hybrid Search:** Combines BM25 keyword retrieval with vector-based semantic retrieval.
- **ChromaDB Integration:** Stores document chunks, embeddings, and metadata persistently.
- **Question Answering:** Ask questions based on uploaded documents.
- **Source Citations:** Answers include references to retrieved document content.
- **Streaming Responses:** Supports streaming answers using Server-Sent Events (SSE).
- **Document Extraction:** Extract structured information using predefined templates or custom fields.
- **Document Management:** View and delete uploaded documents.
- **Adaptive Retrieval:** Automatically adjusts the balance between keyword and semantic search.
- **Faithfulness Checking:** Evaluates whether individual answer claims are supported by cited passages.
- **Retrieval Evaluation:** Compares different retrieval configurations using Hit@k and MRR@k metrics.

## 🧠 Three Key Innovations

### 1. Adaptive Alpha Retrieval

Instead of using a fixed balance between keyword and semantic retrieval, DocRAG dynamically adjusts the alpha value based on the user's query.

- Short queries and identifiers favor keyword retrieval.
- Long natural-language questions favor semantic retrieval.
- Every decision includes a human-readable explanation.

The alpha value controls the retrieval balance:

- `0.0` – Keyword retrieval only.
- `0.5` – Balanced retrieval.
- `1.0` – Semantic retrieval only.

### 2. Claim-by-Claim Faithfulness Checking

The application checks generated answers against the passages cited as their sources.

It identifies claims as:

- Supported
- Partial
- Unsupported
- Uncited
- Invalid citation

This provides an additional layer of transparency when evaluating generated answers.

**Note:** The current faithfulness checker is primarily lexical and does not guarantee complete semantic entailment.

### 3. Retrieval Evaluation

DocRAG evaluates retrieval performance by comparing:

- Fixed alpha = 0.0
- Fixed alpha = 0.25
- Fixed alpha = 0.5
- Fixed alpha = 0.75
- Fixed alpha = 1.0
- Adaptive alpha
- Oracle configuration

Evaluation metrics include:

- Hit@1
- Hit@3
- Hit@k
- Mean Reciprocal Rank (MRR@k)

The evaluation report helps determine whether adaptive retrieval improves document retrieval performance.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| FastAPI | REST API framework |
| ChromaDB | Persistent vector database |
| BM25 | Keyword-based retrieval |
| NumPy | Vector operations |
| Pydantic | Data validation |
| Uvicorn | Application server |
| HTML, CSS, JavaScript | Frontend interface |
| OpenAI-compatible APIs | Optional LLM integration |
| python-docx | DOCX document processing |
| pypdf | PDF text extraction |

## 📂 Project Structure

```text
docrag/
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── rag/
│   ├── __init__.py
│   ├── ingest.py
│   ├── extract.py
│   ├── index.py
│   ├── router.py
│   └── faithful.py
│
├── evaluation/
│   ├── __init__.py
│   ├── run_eval.py
│   └── report.py
│
├── static/
│   └── index.html
│
└── data/
    ├── uploads/
    └── index/
        └── chroma/
```

### Main Components

- `main.py` – FastAPI application and API endpoints.
- `rag/ingest.py` – Document loading and text chunking.
- `rag/index.py` – Hybrid retrieval and ChromaDB integration.
- `rag/router.py` – Adaptive alpha selection.
- `rag/faithful.py` – Citation faithfulness verification.
- `rag/extract.py` – Question answering and structured extraction.
- `evaluation/run_eval.py` – Retrieval evaluation.
- `evaluation/report.py` – Evaluation report generation.
- `static/index.html` – Web-based user interface.

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- GitHub Desktop (optional, for repository management)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/docrag-chromadb.git
```

Navigate into the project directory:

```bash
cd docrag-chromadb
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file by copying `.env.example`.

On Windows:

```bash
copy .env.example .env
```

Configure your environment variables:

```env
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=your_model_name

EMBED_BACKEND=auto
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2

MAX_UPLOAD_MB=25
DATA_DIR=data
```

The LLM configuration is optional. Without an API key, the application uses its available extractive and rule-based fallback functionality.

**Security:** Never commit your `.env` file or expose API keys publicly.

### Step 5: Run the Application

Start the FastAPI server:

```bash
python -m uvicorn main:app --reload
```

Open your browser and visit:

**http://127.0.0.1:8000**

The interactive API documentation is available at:

**http://127.0.0.1:8000/docs**

## 🔄 Application Workflow

1. Upload a supported document.
2. Extract text and divide it into chunks.
3. Generate hashing-based vector representations.
4. Store vectors and metadata in ChromaDB.
5. Build the BM25 keyword retrieval index.
6. Enter a question in the application.
7. Retrieve relevant document chunks using hybrid search.
8. Generate an answer with supporting citations.
9. Run faithfulness checks to evaluate answer claims.

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health status |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/upload` | Upload and index a document |
| DELETE | `/api/documents/{name}` | Delete a document |
| POST | `/api/search` | Perform hybrid search |
| POST | `/api/ask` | Ask questions about documents |
| POST | `/api/ask/stream` | Stream generated answers |
| POST | `/api/extract` | Extract structured information |
| GET | `/api/templates` | Get extraction templates |
| GET | `/api/route?q=...` | Inspect adaptive alpha selection |
| POST | `/api/novelties/query` | Run the three novelty checks |
 
## 📊 Evaluation Metrics

DocRAG uses retrieval metrics to measure how effectively relevant document chunks are retrieved.

- **Hit@1:** Measures whether the first retrieved result is relevant.
- **Hit@3:** Measures whether a relevant result appears within the top three.
- **Hit@k:** Measures whether a relevant result appears within the top k.
- **MRR@k:** Measures the reciprocal rank of the first relevant result.

These metrics help compare fixed-alpha retrieval against adaptive retrieval.

## ⚠️ Current Limitations

- The built-in hashing embedder captures word patterns rather than deep semantic meaning.
- Scanned PDFs require OCR before text extraction.
- Faithfulness checking is lexical and is not a complete semantic verification system.
- LLM-powered functionality requires a correctly configured compatible API provider.
- The default upload size limit is 25 MB.

## 🔮 Future Improvements

Potential areas for future development:

- Integrate stronger semantic embedding models.
- Improve citation verification using semantic entailment.
- Add OCR support for scanned documents.
- Improve retrieval accuracy through advanced reranking.
- Add user authentication and document-level access control.
- Support additional document formats.
- Deploy the application using a production-ready hosting environment.

## 🤝 Contributing

Contributions, suggestions, and bug reports are welcome.

1. Fork the repository.
2. Create a new feature branch.
3. Make your changes.
4. Submit a pull request.


---

**DocRAG – Making document search smarter through hybrid retrieval, adaptive ranking, and citation faithfulness.**
