# DevDocs RAG — Multi-Technology Documentation & Debugging Assistant

DevDocs RAG is a full-stack, production-grade technical documentation and debugging assistant. It retrieves semantically relevant passages from curated official developer documentation across **eight major technical frameworks**, generates grounded answers and structured error diagnoses with verified citations, and provides strict abstention and anti-hallucination safeguards.

---

## 1. Supported Technology Registry

DevDocs RAG features an official, configurable documentation registry supporting eight core technologies with deterministic extraction strategies and version labels:

| Technology | Tech ID | Display Name | Version | Official Root URL | Extracted Pages | Indexed Chunks |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **FastAPI** | `fastapi` | FastAPI | 0.115 | https://fastapi.tiangolo.com/ | 5 | 98 |
| **React** | `react` | React | 19.0 | https://react.dev/ | 5 | 180 |
| **Django** | `django` | Django | 6.1 | https://docs.djangoproject.com/en/stable/ | 5 | 213 |
| **Flask** | `flask` | Flask | 3.1 | https://flask.palletsprojects.com/ | 4 | 110 |
| **Pydantic** | `pydantic` | Pydantic | 2.10 | https://docs.pydantic.dev/latest/ | 4 | 153 |
| **Spring Boot** | `spring-boot` | Spring Boot | 3.4 | https://docs.spring.io/spring-boot/index.html | 13 | 376 |
| **Node.js** | `nodejs` | Node.js | 22.x | https://nodejs.org/docs/latest/api/ | 6 | 1,111 |
| **Go** | `go` | Go (Golang) | 1.24 | https://go.dev/doc/ | 4 | 214 |
| **Total Corpus** | — | — | — | — | **46** | **2,455** |

---

## 2. System Architecture

The following diagram illustrates the complete end-to-end architecture, from multi-technology documentation ingestion and indexing to online retrieval, technology auto-detection, Groq LLM generation, citation validation, and user interaction.

```mermaid
flowchart TD
    subgraph Registry["Official Documentation Registry"]
        R1["FastAPI (v0.115)"]
        R2["React (v19.0)"]
        R3["Django (v6.1)"]
        R4["Flask (v3.1)"]
        R5["Pydantic (v2.10)"]
        R6["Spring Boot (v3.4)"]
        R7["Node.js (v22.x)"]
        R8["Go (v1.24)"]
    end

    subgraph Ingestion["Offline Pipeline: Ingestion & Indexing"]
        Registry --> B["HTTPX Fetcher (Allowed-Host Redirection Validation)"]
        B --> C["Source-Specific DOM Extractor (MkDocs, Pallets, Sphinx, React, Spring, Node, Go)"]
        C --> D["Document Records (JSON with Tech & Version Metadata)"]
        D --> E["Text Chunker (700 chars, 100 overlap, Boundary-aware)"]
        E --> F["Chunk Records (Metadata & Technology Lineage)"]
        F --> G["Embedding Service (all-MiniLM-L6-v2, L2 Normalized)"]
        G --> H[("Unified FAISS Vector Index (2,455 Chunks) + BM25 Index")]
    end

    subgraph OnlineRetrieval["Online Retrieval & Technology Routing"]
        Q["User Query / Stack Trace"] --> TD{"Technology Detection (Auto / Explicit)"}
        TD --> QE["Query Embedder (all-MiniLM-L6-v2)"]
        QE --> FS["FAISS Cosine Similarity Search"]
        H -.-> FS
        FS --> TF["Technology & Version Metadata Filter"]
        TF --> RF{"Relevance Score >= Threshold (0.30)?"}
        RF -- "Below Threshold" --> AB["Abstain (Safe Fallback Response)"]
        RF -- "Above Threshold" --> CA["Context Assembler (Budget-bounded [S1], [S2]...)"]
    end

    subgraph LLMOrchestration["LLM Orchestration & Verification"]
        CA --> GP["Prompt Construction (System, Guardrails, Context)"]
        GP --> GL["Groq LLM Client (OpenAI-compatible Chat API)"]
        GL --> RP["Raw Completion Response"]
        RP --> CV{"Citation & Schema Validation"}
        CV -- "Invalid Citations / Malformed JSON" --> CR["Corrective Retry (1 retry with feedback)"]
        CR --> GL
        CV -- "Valid Citations" --> SC["Syntactically Verified Response"]
        CR -- "Retry Exhausted" --> FB["Deterministic Safe Fallback"]
    end

    subgraph UserInterface["User Interface (React + Vite + TypeScript)"]
        SC --> FE["Interactive Frontend"]
        FB --> FE
        AB --> FE
        FE --> M1["Ask DevDocs Mode (Tech Selector, Grounded Q&A, Badges)"]
        FE --> M2["Debug Assistant Mode (Tech Selector, Root Cause, Verified Fixes)"]
    end
```

---

## 3. Technology Stack

### Backend
- **Framework:** FastAPI (Python 3.12+) with Uvicorn ASGI server
- **LLM Provider:** Groq SDK (`groq`) using `openai/gpt-oss-120b` or `llama-3.3-70b-versatile`
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
- **Vector Index:** FAISS (`IndexFlatIP`, CPU-optimized exact inner-product with 2,455 indexed vectors) + Okapi BM25 lexical index
- **Data Validation:** Pydantic v2 & Pydantic-Settings
- **HTML Extraction:** BeautifulSoup 4 with source-tailored extraction strategies (`nodejs_api`, `spring_docs`, `django_sphinx`, `flask_pallets`, `fastapi_mkdocs`, `react_dev`, `go_pkg`)
- **Testing:** Pytest (207 unit and regression tests locally; 204 unit/API tests + 3 live-index tests) & GitHub Actions CI (`backend-tests` + `frontend-checks`)

### Frontend
- **Framework:** React 18 with TypeScript
- **Build Tool:** Vite
- **Components:** Technology selector dropdowns (Auto-detect + 8 technologies), Grounded Source Cards, Citation pills, Ecosystem badges
- **Linter:** Oxlint (0 warnings, 0 errors)

### Infrastructure & Deployment
- **Containerization:** Docker & Docker Compose
- **Web Server:** Nginx (Alpine) acting as static host and reverse proxy (`/api/` -> FastAPI)
- **Health Checks:** Native Docker Compose healthcheck probes on `/api/v1/health/`

---

## 4. API Endpoints

### 1. Documentation Registry
```http
GET /api/v1/registry/
```
**Response (200 OK):**
```json
[
  {
    "tech_id": "fastapi",
    "display_name": "FastAPI",
    "root_url": "https://fastapi.tiangolo.com/",
    "version": "0.115",
    "enabled": true
  },
  {
    "tech_id": "react",
    "display_name": "React",
    "root_url": "https://react.dev/",
    "version": "19.0",
    "enabled": true
  },
  {
    "tech_id": "spring-boot",
    "display_name": "Spring Boot",
    "root_url": "https://docs.spring.io/spring-boot/index.html",
    "version": "3.4",
    "enabled": true
  }
]
```

### 2. Retrieval (`semantic`, `bm25`, `hybrid`)
```http
POST /api/v1/retrieve/
Content-Type: application/json
```
**Request Body (Semantic — Default):**
```json
{
  "query": "How do I configure Spring Boot profiles?",
  "technology": "spring-boot",
  "retrieval_mode": "semantic",
  "top_k": 3,
  "min_score": 0.30
}
```
**Request Body (BM25 Lexical):**
```json
{
  "query": "ERR_MODULE_NOT_FOUND package.json",
  "technology": "nodejs",
  "retrieval_mode": "bm25",
  "bm25_min_score": 0.5,
  "top_k": 5
}
```
**Request Body (Hybrid RRF):**
```json
{
  "query": "FastAPI Depends validation",
  "technology": "fastapi",
  "retrieval_mode": "hybrid",
  "rrf_k": 60,
  "min_score": 0.30,
  "top_k": 5
}
```
**Response (200 OK):**
```json
{
  "query": "How do I configure Spring Boot profiles?",
  "total_results": 3,
  "detected_technology": "spring-boot",
  "retrieval_mode": "semantic",
  "results": [
    {
      "chunk_id": "e17704978949b4a663134ff87967481b1f7cb5f474a4262c035944fae02e75bf_0",
      "text": "Spring Profiles provide a way to segregate parts of your application configuration...",
      "source_url": "https://docs.spring.io/spring-boot/reference/features/profiles.html",
      "document_id": "e17704978949b4a663134ff87967481b1f7cb5f474a4262c035944fae02e75bf",
      "section_title": "Adding Active Profiles",
      "score": 0.732,
      "technology": "spring-boot",
      "doc_version": "3.4"
    }
  ]
}
```

### 3. Grounded Question Answering (RAG)
```http
POST /api/v1/ask/
Content-Type: application/json
```
**Request Body:**
```json
{
  "query": "How do I declare state in React using useState?",
  "technology": "react",
  "top_k": 5
}
```
**Response (200 OK):**
```json
{
  "query": "How do I declare state in React using useState?",
  "answer": "To declare a state variable in React, call the `useState` Hook at the top level of your component [S1]. It returns an array with the current state value and a setter function [S1].",
  "sources": [
    {
      "source_id": "S1",
      "chunk_id": "chunk_react_usestate_0",
      "document_id": "doc_react_usestate",
      "section_title": "useState",
      "source_url": "https://react.dev/reference/react/useState",
      "score": 0.742,
      "technology": "react",
      "doc_version": "19.0"
    }
  ],
  "total_sources": 1,
  "model": "openai/gpt-oss-120b",
  "detected_technology": "react"
}
```

### 4. Documentation-Grounded Debugging Assistant
```http
POST /api/v1/debug/
Content-Type: application/json
```
**Request Body:**
```json
{
  "error_message": "org.springframework.beans.factory.NoSuchBeanDefinitionException: No qualifying bean of type 'UserService'",
  "technology": "spring-boot",
  "language": "Java",
  "context": "Calling controller endpoint with injected UserService"
}
```
**Response (200 OK):**
```json
{
  "error_summary": "NoSuchBeanDefinitionException indicates that Spring Boot's ApplicationContext could not locate a registered bean definition for 'UserService'.",
  "likely_causes": [
    {
      "cause": "Missing component scanning annotation",
      "explanation": "Spring cannot instantiate or inject beans unless the class is annotated with @Service, @Component, or defined in a @Configuration class [S1].",
      "citations": ["S1"]
    }
  ],
  "diagnostic_checks": [
    "Verify that UserService is annotated with @Service or @Component",
    "Check that UserService is located inside the base package scanned by @SpringBootApplication"
  ],
  "suggested_fixes": [
    {
      "fix": "Annotate UserService with @Service",
      "explanation": "Add @Service above the UserService class definition so component scanning detects it [S1].",
      "citations": ["S1"]
    }
  ],
  "sources": [
    {
      "source_id": "S1",
      "chunk_id": "da4663c0b2f73703f97309a13e49a0cecc790146e879cca04e1794b8c32de350_0",
      "document_id": "da4663c0b2f73703f97309a13e49a0cecc790146e879cca04e1794b8c32de350",
      "section_title": "Spring Beans and Dependency Injection",
      "source_url": "https://docs.spring.io/spring-boot/reference/using/spring-beans-and-dependency-injection.html",
      "score": 0.718,
      "technology": "spring-boot",
      "doc_version": "3.4"
    }
  ],
  "total_sources": 1,
  "uncertainty_notes": [],
  "model": "openai/gpt-oss-120b",
  "detected_technology": "spring-boot"
}
```

---

## 5. Retrieval Methodology & Benchmark Evaluation

### Retrieval Backends
DevDocs RAG supports three retrieval backends sharing a unified `RetrievalService` interface (`backend/app/retrieval/service.py`):
1. **`semantic` (Default):** Dense cosine similarity over L2-normalized 384d `all-MiniLM-L6-v2` embeddings in FAISS `IndexFlatIP`, with configurable `RETRIEVAL_MIN_SCORE` (default `0.30`).
2. **`bm25`:** Pure-Python Okapi BM25 (`k1=1.5, b=0.75`) with technical identifier tokenization (`backend/app/retrieval/bm25.py`).
3. **`hybrid`:** Reciprocal Rank Fusion (`RRF(d) = Σ 1 / (k + rank(d))`, default `rrf_k=60`) combining FAISS semantic candidates and BM25 lexical candidates while preserving semantic OOD relevance gating.

### Evaluation Metric Definitions (Document-Level)
For each answerable query $q$, let $R(q)$ be the set of all verified relevant `document_id`s and $D_K(q)$ be the deduplicated top-$K$ retrieved `document_id`s:
- **Recall@K:** $\frac{|R(q) \cap D_K(q)|}{|R(q)|}$ — measures completeness across all known relevant documents.
- **Hit Rate@K:** $1$ if $|R(q) \cap D_K(q)| > 0$ else $0$ — measures whether at least one relevant document appears in top $K$.
- **Precision@K:** $\frac{|R(q) \cap D_K(q)|}{K}$ (standard fixed-$K$ denominator; retrieved-normalized variant also computed).
- **MRR:** Mean of $1 / \text{rank}_1(q)$ where $\text{rank}_1(q)$ is the 1-based rank of the first relevant document ($0$ if none).
- **nDCG@K:** Normalized Discounted Cumulative Gain using $(2^{\text{rel}_i} - 1) / \log_2(i + 1)$ supporting both graded and binary relevance.
- **OOD Abstention Metrics:** Treats unanswerable/OOD queries that abstain (0 chunks above `min_score`) as positive (`TP`), reporting OOD TPR (Recall), In-Domain False Rejection Rate (`FPR`), OOD Precision, OOD F1, and Confusion Matrix.

> **Important Historical Correction:** Earlier reports listed `100% Recall@5` on the 44-query legacy dataset (`retrieval_eval_dataset.json`), which actually measured **Hit Rate@K** rather than document-level **Recall@K**. Those numbers are separated below from the corrected legacy evaluation and the new 260-query benchmark (`benchmark_dataset_v2.json`).

### Benchmark Results Summary

#### A. Legacy 44-Query Dataset (`retrieval_eval_dataset.json`, Global Semantic, `min_score=0.30`)
| Run | Corpus Chunks | Doc Recall@1 | Hit Rate@1 | Doc Recall@5 | Hit Rate@5 | MRR | nDCG@5 | OOD TPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical (pre-fix, HitRate labeled as Recall) | 2,316 | — | 85.00% | — | 100.00% | 0.9146 | — | 50.00% |
| **Corrected Legacy Evaluation** | 2,455 | **80.00%** | **82.50%** | **100.00%** | **100.00%** | **0.9021** | **0.9271** | **50.00%** |

#### B. New 260-Query Benchmark (`benchmark_dataset_v2.json`) — Held-Out `test` Split (N=133: 120 in-domain, 13 OOD)
Source Snapshot: `7c5a593` (`git_working_tree_clean: True` at suite start) | Dataset SHA-256: `0537fc9efbbb58f85e02bd9f9324f0e76bb0057c126642166c344656cf5f0318`.
See [`backend/data/eval/DATASET_README.md`](backend/data/eval/DATASET_README.md) and [`backend/data/eval/benchmark_report.md`](backend/data/eval/benchmark_report.md) for full details, including `val` split (N=64) threshold calibration.

| Configuration | Semantic `min_score` | `bm25_min_score` | Recall@1 | Recall@3 | Recall@5 | HitRate@5 | Precision@5 | MRR | nDCG@5 | OOD TPR | In-Domain FRR | OOD F1 | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `semantic_global` | 0.30 | — | 82.01% | 93.68% | 94.24% | 98.33% | 21.83% | 0.9403 | 0.9273 | 7.69% | 0.00% | 0.1429 | 13.06 |
| `semantic_filtered` | 0.30 | — | 83.68% | 94.10% | 94.65% | 98.33% | 22.00% | 0.9486 | 0.9346 | 7.69% | 0.00% | 0.1429 | 12.12 |
| `semantic_auto` | 0.30 | — | 83.68% | 93.68% | 94.24% | 98.33% | 21.83% | 0.9486 | 0.9334 | 7.69% | 0.00% | 0.1429 | 11.97 |
| `bm25_global` | — | 0.00 | 77.85% | 93.19% | 94.31% | 98.33% | 21.67% | 0.9125 | 0.8997 | 0.00% | 0.00% | 0.0000 | 0.71 |
| `bm25_filtered` | — | 0.00 | 80.76% | 95.83% | 96.25% | 100.00% | 22.33% | 0.9389 | 0.9250 | 0.00% | 0.00% | 0.0000 | 0.80 |
| `hybrid_global` (`rrf_k=60`) | 0.30 | 0.00 | 86.04% | 94.79% | 96.04% | 100.00% | 22.17% | 0.9674 | 0.9462 | 7.69% | 0.00% | 0.1429 | 12.98 |
| `hybrid_filtered` (`rrf_k=60`) | 0.30 | 0.00 | 87.29% | 94.38% | 95.21% | 100.00% | 21.83% | 0.9771 | 0.9475 | 7.69% | 0.00% | 0.1429 | 13.38 |
| `semantic_global` (`val`-calibrated) | 0.45 | — | 82.01% | 93.68% | 94.24% | 98.33% | 21.83% | 0.9403 | 0.9273 | **61.54%** | **0.00%** | **0.7619** | 18.06 |
| `hybrid_global` (`val`-calibrated) | 0.45 | 0.00 | **86.04%** | **94.79%** | **96.32%** | **100.00%** | **22.33%** | **0.9674** | **0.9477** | **61.54%** | **0.00%** | **0.7619** | 19.62 |

### Known Limitations
- **OOD Similarity Overlap:** Related-but-unindexed queries (e.g., Flask-SQLAlchemy, FastAPI WebSockets) share domain vocabulary with indexed pages and score `0.30–0.44` under `all-MiniLM-L6-v2`. Calibrating `min_score` on `val` from `0.30` to `0.45` improves held-out OOD TPR from `7.69%` to `61.54%` with `0.00%` In-Domain False Rejection Rate.
- **Benchmark Provenance:** `benchmark_dataset_v2.json` is machine-assisted and verified against indexed metadata rather than drawn from an external production query log.
- **Semantic Entailment:** Citation validation verifies source ID allowlists and URL domains, not full semantic NLI entailment of every sentence.

---

## 6. Setup & Running Instructions

### Option 1: Running with Docker Compose (Recommended)

1. **Configure Environment:**
   ```bash
   cp .env.example .env
   ```
   Provide your Groq API key:
   ```env
   GROQ_API_KEY=gsk_your_actual_groq_api_key_here
   ```

2. **Start Services:**
   ```bash
   docker compose up -d --build
   ```

3. **Access Services:**
   - **Frontend UI:** [http://localhost:3000](http://localhost:3000)
   - **Backend API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
   - **Health Endpoint:** [http://localhost:8000/api/v1/health/](http://localhost:8000/api/v1/health/)
   - **Registry Endpoint:** [http://localhost:8000/api/v1/registry/](http://localhost:8000/api/v1/registry/)

4. **Stop Services:**
   ```bash
   docker compose down
   ```

---

### Option 2: Running Locally (Windows PowerShell)

#### Backend Setup
```powershell
# 1. Activate Python virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r backend\requirements.txt

# 3. Configure environment
$env:GROQ_API_KEY="gsk_your_groq_api_key"

# 4. Ingest and build multi-technology index (if rebuilding)
python -m app.ingestion.pipeline
python -m app.chunking.pipeline
python -m app.vector_store.pipeline

# 5. Start FastAPI server
cd backend
uvicorn app.main:app --reload --port 8000
```

#### Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```

---

## 7. Verification & Test Execution

### Running Backend Unit & Regression Tests (207 Tests)
```powershell
.venv\Scripts\python.exe -m pytest backend/tests/ -v
```
*All 207 tests pass locally across registry, ingestion, extraction, chunking, vector index, BM25/hybrid retrieval, evaluation metrics, strict ground-truth/leakage validation, citation validation, RAG generation, and debugging assistant (204 unit/API tests run in GitHub Actions CI excluding the 3 local-index `live_coverage` tests).*

### Running Retrieval & OOD Benchmark Evaluation
```powershell
# Corrected legacy 44-query evaluation
.venv\Scripts\python.exe backend/scripts/evaluate_retrieval.py --dataset data/eval/retrieval_eval_dataset.json

# Held-out v2 benchmark (e.g., Hybrid RRF with global or filtered mode)
.venv\Scripts\python.exe backend/scripts/evaluate_retrieval.py `
  --dataset data/eval/benchmark_dataset_v2.json `
  --split test `
  --backend hybrid `
  --filter-mode global `
  --min-score 0.45 `
  --output data/eval/benchmark_hybrid_test.json
```

### Building, Linting, and Testing Frontend
```powershell
cd frontend
npm run lint    # Oxlint check (0 errors, 0 warnings)
npm run build   # TypeScript compilation & Vite bundle
npm test        # 22 unit & regression tests via Node test runner
```

---

## 8. Release Readiness Assessment

| Verification Area | Status | Evidence |
| :--- | :--- | :--- |
| **Backend Test Suite** | Passed | 207 / 207 tests passing locally; 204 / 204 unit/API tests passing in GitHub Actions CI |
| **GitHub Actions CI** | Passed | `.github/workflows/ci.yml` (`backend-tests` + `frontend-checks`) passing on PR #2 |
| **Official Tech Registry** | Verified | 8 technologies configured with approved hosts, versions & strategies |
| **Vector Store Index** | Built | 2,455 chunks across 46 documents indexed in unified FAISS store |
| **Frontend TypeScript & Tests** | Passed | `tsc -b`, `vite build`, and 22/22 unit tests passing |
| **Frontend Linter** | Passed | Oxlint verified with 0 errors, 0 warnings |
| **Held-Out Test Benchmark (`v2`)** | Measured | `hybrid_global` (`min_score=0.45`): 96.32% Doc Recall@5, 0.9674 MRR, 61.54% OOD TPR, 0.00% FRR |
| **Docker Compose** | Config Valid | `docker compose config --quiet` exit 0 (daemon not running during final Windows host check) |
| **Security & Secrets** | Verified | No API keys committed; clean `.env.example` template; diagnostic secrets redacted |
