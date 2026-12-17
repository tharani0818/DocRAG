# DocRAG – Hybrid Search Retrieval-Augmented Generation with ChromaDB 📚

### An Adaptive Hybrid Retrieval-Augmented Question Answering System

DocRAG is an AI-powered document question-answering application that combines **Hybrid Retrieval-Augmented Generation (RAG)** with **ChromaDB persistent vector storage** to retrieve relevant information from uploaded documents and generate answers with source citations.

The system integrates BM25 keyword retrieval with vector-based similarity search using a lightweight hashing-based embedder. It also introduces adaptive retrieval, claim-by-claim citation faithfulness checking, and retrieval evaluation.

The project aims to make information retrieval from personal documents more accurate, transparent, and accessible through an interactive web-based interface.

---

## 📌 Project Overview

Finding specific information in lengthy documents can be challenging, especially when documents contain technical terminology, numerical information, tables, and multiple sections.

Traditional keyword search may fail to identify relevant passages when users express questions differently from the wording used in documents. Similarly, general-purpose language models may generate answers that are not adequately supported by the available sources.

DocRAG addresses these challenges by combining:

- Document ingestion and text preprocessing.
- Section-aware document chunking.
- BM25 keyword-based retrieval.
- Vector-based semantic retrieval.
- Persistent vector storage using ChromaDB.
- Query-adaptive retrieval balancing.
- Context-grounded answer generation.
- Source citations and citation verification.
- Claim-by-claim faithfulness checking.
- Retrieval performance evaluation.

The system follows a hybrid RAG architecture in which relevant document passages are retrieved first and then used as context for generating answers.

---

## 🎯 Objectives

- Develop a document-based question-answering system using RAG.
- Support multiple document formats.
- Implement hybrid retrieval using BM25 and vector similarity.
- Store document embeddings and metadata persistently using ChromaDB.
- Introduce adaptive alpha selection based on query characteristics.
- Generate answers with references to retrieved document passages.
- Verify answer claims against their cited sources.
- Evaluate retrieval configurations using Hit@K and MRR@K.
- Provide an interactive web interface for document interaction.

---

## 📄 Supported Document Formats

The application currently supports five document formats:

| **Format** | **Description** |
|---|---|
| PDF | Portable Document Format |
| DOCX | Microsoft Word documents |
| TXT | Plain text files |
| MD | Markdown documents |
| CSV | Comma-separated value files |

The application extracts text from uploaded documents and prepares it for indexing and retrieval.

---

## 🏗️ System Architecture

The project consists of two major workflows.

### 1. Offline Document Processing and Index Construction

**Document ingestion**

1. Upload a supported document.
2. Validate the file extension and file size.
3. Extract text from the document.
4. Process extracted text and clean formatting issues.
5. Identify section headings where possible.
6. Divide the extracted content into overlapping chunks.
7. Associate each chunk with metadata such as document name, page number, and section heading.

**Hybrid knowledge-base construction**

1. Generate vector representations using the hashing-based embedder.
2. Store document chunks, embeddings, and metadata in ChromaDB.
3. Build the BM25 keyword retrieval index.
4. Maintain document information for retrieval and source referencing.
5. Persist the vector database locally for reuse.

### 2. Online Question Answering

When a user submits a question:

1. The web interface receives the user's question.
2. The application processes the query.
3. The adaptive router determines the keyword-semantic retrieval balance when adaptive mode is enabled.
4. BM25 performs keyword-based retrieval.
5. The hashing embedder generates a query vector.
6. ChromaDB performs vector similarity search.
7. The keyword and semantic rankings are combined using weighted Reciprocal Rank Fusion.
8. The most relevant document passages are selected.
9. The retrieved passages are supplied as context to the answer-generation component.
10. The application generates an answer with source citations.
11. The faithfulness checker evaluates claims against their cited passages.
12. The web interface displays the answer and supporting source information.

---

## 🧠 Models and Algorithms

### 1. Hashing-Based Embedding Model

**Custom Hashing Embedder**

The project uses a lightweight hashing-based embedding approach implemented using NumPy.

It represents text using:

- Word features.
- Word-pair features.
- Character trigram features.
- Signed feature hashing.

The resulting vectors are used for similarity-based retrieval.

**Configuration:**

| **Parameter** | **Value** |
|---|---|
| Embedding method | Signed feature hashing |
| Vector dimension | 1,024 |
| Implementation | NumPy |
| Model name | hash-1024 |
| External embedding API | Not required |

This approach provides a lightweight embedding mechanism without requiring a separately hosted embedding model.

### 2. Keyword Retrieval

**BM25Plus**

BM25Plus is used for lexical retrieval based on matching query terms against document chunks.

It helps retrieve passages containing important keywords, identifiers, and numerical information.

### 3. Vector Search

**ChromaDB**

ChromaDB is used as the persistent vector database.

Its responsibilities include:

- Storing document embeddings.
- Storing document text and metadata.
- Performing vector similarity search.
- Retrieving relevant document chunks.
- Persisting indexed data locally.

The application uses an embedded ChromaDB configuration by default, so a separately hosted vector database is not required.

### 4. Hybrid Retrieval

**Weighted Reciprocal Rank Fusion (RRF)**

The system combines keyword and semantic retrieval rankings using an alpha-weighted Reciprocal Rank Fusion approach.

The fusion formula is:

\[
Score(d)=
\frac{1-\alpha}{k+rank_{BM25}(d)+1}
+
\frac{\alpha}{k+rank_{Vector}(d)+1}
\]

where:

- \(d\) represents a retrieved document chunk.
- \(\alpha\) controls the retrieval balance.
- \(rank_{BM25}\) represents the keyword retrieval rank.
- \(rank_{Vector}\) represents the vector retrieval rank.
- \(k\) is the RRF ranking constant, set to 60.

The alpha parameter controls the retrieval strategy:

| **Alpha Value** | **Retrieval Strategy** |
|---|---|
| 0.0 | Keyword retrieval only |
| 0.25 | Keyword-dominant hybrid retrieval |
| 0.5 | Balanced hybrid retrieval |
| 0.75 | Semantic-dominant hybrid retrieval |
| 1.0 | Vector retrieval only |

The system uses the combined ranking to select relevant document passages.

---

## 💡 Three Key Innovations

### 1. Adaptive Alpha Retrieval

**Implementation: `rag/router.py`**

Traditional hybrid retrieval systems commonly use a fixed alpha value to balance keyword and semantic retrieval.

DocRAG introduces an adaptive alpha mechanism that selects the retrieval balance based on the characteristics of the user's query.

The router considers signals such as:

- Query length.
- Presence of numbers.
- Identifiers and proper nouns.
- Quoted phrases.
- Natural-language question patterns.
- Explanation-oriented expressions such as why, how, and explain.

**Retrieval behavior:**

- Short queries and identifiers lean toward keyword retrieval.
- Queries containing exact numbers or quoted phrases favor lexical matching.
- Longer natural-language questions lean toward semantic retrieval.
- Queries without strong signals retain a balanced configuration.

The alpha selection function returns both the selected value and a human-readable explanation.

This makes retrieval decisions more transparent and query-dependent.

### 2. Claim-by-Claim Citation Faithfulness Checking

**Implementation: `rag/faithful.py`**

Traditional RAG systems may generate answers with citations without checking whether each cited passage actually supports the corresponding statement.

DocRAG introduces a claim-level faithfulness checking mechanism.

The system:

1. Splits generated answers into individual claims.
2. Identifies citations associated with each claim.
3. Checks whether the cited chunk exists among the retrieved sources.
4. Compares claim terms with the cited passage.
5. Checks whether numerical values are present in the cited evidence.
6. Assigns a verification verdict to each claim.

**Supported verdict categories:**

| **Verdict** | **Description** |
|---|---|
| Supported | The cited passage sufficiently matches the claim |
| Partial | The cited passage provides partial support |
| Unsupported | The cited passage provides insufficient evidence |
| Uncited | The claim does not have a citation |
| Invalid Citation | The cited chunk was not among the retrieved sources |

The system also calculates an overall faithfulness score and reports the proportion of claims associated with citations.

**Important:** The current implementation uses lexical evidence matching. It is useful for identifying missing citations, incorrect numerical values, and unrelated sources, but it does not guarantee complete semantic entailment.

### 3. Retrieval Evaluation

**Implementation: `evaluation/run_eval.py` and `evaluation/report.py`**

DocRAG introduces a retrieval evaluation mechanism to compare different retrieval configurations.

The system evaluates:

- Fixed alpha = 0.0
- Fixed alpha = 0.25
- Fixed alpha = 0.5
- Fixed alpha = 0.75
- Fixed alpha = 1.0
- Adaptive alpha
- Oracle configuration

The evaluation compares retrieval performance using predefined question-answer evidence labels.

**Evaluation metrics:**

- Hit@1
- Hit@3
- Hit@K
- Mean Reciprocal Rank (MRR@K)

The oracle configuration selects the best-performing fixed alpha for each evaluation question and serves as an upper-bound comparison among the tested fixed configurations.

The evaluation report also compares the adaptive retrieval results against fixed-alpha configurations.

**Important:** The oracle is an evaluation reference, not a retrieval strategy available to ordinary users.

---

## ✂️ Document Chunking

DocRAG uses paragraph-aware, word-aligned sliding-window chunking.

The chunking process attempts to preserve paragraph boundaries and avoids splitting words unnecessarily.

| **Parameter** | **Configuration** |
|---|---|
| Chunk size | 900 characters |
| Chunk overlap | 150 characters |
| Chunking method | Paragraph-aware |
| Overlap strategy | Word-aligned |
| Metadata | Document, page, heading |
| Supported input | PDF, DOCX, TXT, MD, CSV |

Overlapping chunks preserve surrounding context between consecutive passages and help reduce information loss at chunk boundaries.

Each chunk is associated with a unique identifier and source metadata to support retrieval and citation.

---

## 📊 Retrieval and Faithfulness Evaluation

The evaluation module provides several ways to inspect the behavior of the three innovations.

### Retrieval Configuration Comparison

The system compares fixed alpha values with adaptive retrieval.

| **Configuration** | **Description** |
|---|---|
| Alpha = 0.0 | Keyword-only retrieval |
| Alpha = 0.25 | Keyword-heavy retrieval |
| Alpha = 0.5 | Balanced retrieval |
| Alpha = 0.75 | Semantic-heavy retrieval |
| Alpha = 1.0 | Vector-only retrieval |
| Adaptive | Query-dependent retrieval |
| Oracle | Best fixed alpha for each question |

### Retrieval Metrics

| **Metric** | **Purpose** |
|---|---|
| Hit@1 | Measures whether the first retrieved chunk is relevant |
| Hit@3 | Measures whether a relevant chunk appears in the top three |
| Hit@K | Measures whether a relevant chunk appears within the top K |
| MRR@K | Measures the reciprocal rank of the first relevant chunk |

### Faithfulness Evaluation

The faithfulness module evaluates answer claims and their citations.

It checks:

- Correctly supported claims.
- Partially supported claims.
- Unsupported claims.
- Claims without citations.
- Invalid citation identifiers.
- Numerical inconsistencies.

The evaluation report also includes evidence snippets and source page information where available.

**Note:** Retrieval and faithfulness scores depend on the indexed documents, queries, and evaluation data. No fixed performance improvement is claimed without experimental results.

---

## 🛠️ Technology Stack

| **Category** | **Technologies** |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25Plus |
| Vector Representation | Custom Hashing Embedder |
| Numerical Processing | NumPy |
| API Validation | Pydantic |
| LLM Integration | OpenAI-compatible APIs, Anthropic API |
| Document Processing | pypdf, python-docx, CSV |
| Frontend | HTML, CSS, JavaScript |
| Application Server | Uvicorn |
| Environment Configuration | python-dotenv |
| Evaluation | Hit@K, MRR@K |

---

## 📁 Project Structure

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
│   ├── index.py
│   ├── router.py
│   ├── faithful.py
│   └── extract.py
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

**`main.py`**

- Initializes the FastAPI application.
- Handles document uploads and deletion.
- Provides search and question-answering endpoints.
- Provides streaming responses.
- Exposes novelty and evaluation functionality.

**`rag/ingest.py`**

- Loads supported document formats.
- Extracts document text.
- Cleans extracted PDF text.
- Performs paragraph-aware chunking.
- Preserves page and section-heading metadata.

**`rag/index.py`**

- Implements the hashing-based embedder.
- Builds the BM25 keyword index.
- Integrates persistent ChromaDB storage.
- Performs hybrid retrieval.
- Combines rankings using weighted RRF.

**`rag/router.py`**

- Implements adaptive alpha selection.
- Analyzes query characteristics.
- Returns the selected alpha and its explanation.

**`rag/faithful.py`**

- Normalizes citation formats.
- Splits answers into claims.
- Checks claim-level evidence.
- Detects unsupported and invalid citations.
- Calculates faithfulness scores.

**`rag/extract.py`**

- Handles question answering.
- Integrates optional LLM providers.
- Generates streaming answers.
- Provides extractive fallback answering.
- Supports structured document extraction.
- Associates answers with source citations.

**`evaluation/run_eval.py`**

- Compares fixed-alpha retrieval configurations.
- Evaluates adaptive retrieval.
- Calculates Hit@K and MRR@K.
- Provides oracle comparisons.

**`evaluation/report.py`**

- Generates per-question reports.
- Compares retrieval configurations.
- Integrates faithfulness results.
- Produces evidence-based evaluation summaries.

**`static/index.html`**

- Provides the web-based user interface.
- Supports document interaction.
- Displays search results and answers.
- Provides access to the three novelty reports.

---

## 🚀 Running the Project

The application is designed to run locally on Windows, Linux, and macOS.

### Prerequisites

- Python 3.10 or later.
- Git.
- A code editor such as Visual Studio Code.
- An optional OpenAI-compatible or Anthropic API key for LLM-powered functionality.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/docrag-chromadb.git
```

Navigate to the project directory:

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

For Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file from the example configuration:

**Windows:**

```bash
copy .env.example .env
```

Configure your optional LLM provider:

```env
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=your_model_name

EMBED_BACKEND=auto
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2

MAX_UPLOAD_MB=25
DATA_DIR=data
```

For Anthropic integration, configure:

```env
ANTHROPIC_API_KEY=your_api_key
```

The LLM integration is optional. Without a configured provider, the application can use its extractive answer and rule-based extraction fallback.

**Security:** Never upload `.env` files or real API keys to GitHub.

### Step 5: Start the Application

Run the FastAPI application:

```bash
python -m uvicorn main:app --reload
```

Open the application in your browser:

**http://127.0.0.1:8000**

The interactive API documentation is available at:

**http://127.0.0.1:8000/docs**

The health endpoint is available at:

**http://127.0.0.1:8000/health**

---

## 🔌 API Endpoints

The FastAPI backend exposes the following endpoints:

| **Method** | **Endpoint** | **Description** |
|---|---|---|
| GET | `/health` | Application health status |
| GET | `/api/templates` | Retrieve extraction templates |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/upload` | Upload and index a document |
| DELETE | `/api/documents/{name}` | Delete a document |
| POST | `/api/search` | Perform hybrid retrieval |
| POST | `/api/ask` | Ask questions about documents |
| POST | `/api/ask/stream` | Stream generated answers |
| POST | `/api/extract` | Extract structured information |
| GET | `/api/route?q=...` | Inspect adaptive alpha selection |
| POST | `/api/novelties/query` | Run all three novelty checks for a question |

For search and question-answering requests, passing `alpha: null` enables adaptive alpha selection.

---

## 💬 Example Usage

Users can interact with the application by uploading documents and asking questions such as:

- What are the main points discussed in this document?
- Summarize the important sections of the uploaded PDF.
- What requirements are mentioned in the document?
- Find the specific numerical information related to a particular topic.
- Extract important information using a predefined template.
- Which page contains the information related to my question?

The application retrieves relevant passages and generates answers with source references where supported by the available content.

---

## 🔍 Using the Three Innovations

The application provides two ways to explore its three innovations.

### 1. Run Three Novelties on My Question

- Enter a question in the application.
- Run the novelty analysis.
- Inspect the selected adaptive alpha.
- Compare retrieval results across different alpha values.
- Review answer faithfulness and cited evidence.
- Examine the retrieval comparison report.

### 2. Run Three Novelties on My Documents

- Upload and index documents.
- Select the uploaded document or document collection.
- Generate evaluation questions from the available passages.
- Run the retrieval evaluation.
- Compare fixed-alpha and adaptive configurations.
- Inspect the generated evaluation report.

When an LLM API key is configured, the evaluation module can generate natural-language paraphrases of questions. Without an API key, it uses template-based questions derived from document passages.

These two evaluation modes have different characteristics, so their results should be interpreted accordingly.

---

## ⚠️ Limitations

- The hashing-based embedder captures word patterns rather than deep contextual meaning.
- Semantic retrieval may be weaker than retrieval using pretrained embedding models.
- Scanned PDFs require OCR before text extraction.
- The faithfulness checker uses lexical matching and cannot guarantee semantic correctness.
- Generated answers may contain inaccurate or incomplete information.
- LLM-powered functionality depends on an available and correctly configured provider.
- Retrieval performance depends on document quality, chunking, and query characteristics.
- The current implementation is designed primarily for local development rather than large-scale production deployment.

---

## 🔮 Future Enhancements

Potential improvements include:

- Integrating pretrained semantic embedding models.
- Implementing cross-encoder-based reranking.
- Improving adaptive alpha selection using retrieval feedback.
- Adding OCR support for scanned PDF documents.
- Improving claim verification through semantic entailment models.
- Adding more advanced document extraction capabilities.
- Supporting additional document formats.
- Improving retrieval evaluation with larger benchmark datasets.
- Adding user authentication and document-level access control.
- Deploying the application using a production-ready environment.
- Improving document management and multi-user support.

---

## 🔐 Security Considerations

- API keys should be stored in environment variables.
- `.env` files should never be committed to public repositories.
- Uploaded documents should be handled with appropriate access controls.
- Production deployments should implement authentication and authorization.
- File uploads should be validated and restricted by size and type.

---

## 🤝 Contributing

Contributions, suggestions, and bug reports are welcome.

1. Fork the repository.
2. Create a new feature branch.
3. Implement your changes.
4. Test the functionality.
5. Submit a pull request.

---

## 📄 License

No open-source license has currently been specified.

A suitable license can be added depending on the intended distribution and usage of the project.

---

## 👩‍💻 Project

**DocRAG – Hybrid Search Retrieval-Augmented Generation with ChromaDB**

An AI/ML project exploring hybrid information retrieval, adaptive ranking, persistent vector databases, and citation faithfulness in document-based question-answering systems.

**Core Concept:** FastAPI + BM25 + Hashing-Based Vector Retrieval + ChromaDB + Adaptive Alpha + Claim-Level Faithfulness Checking.

---

*Built with Python, FastAPI, ChromaDB, NumPy, BM25Plus and modern web technologies.*
