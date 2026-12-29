# DevDocs RAG Benchmark Dataset v2 (`benchmark_dataset_v2.json`)

## 1. Overview & Purpose

`benchmark_dataset_v2.json` is a 260-query retrieval and out-of-domain (OOD) abstention benchmark grounded in the 46 official documentation pages (2,455 chunks) indexed in DevDocs RAG.

It was created to address the limitations of the legacy 44-query `retrieval_eval_dataset.json`:
1. Expanded sample size from 44 to **260 queries** (234 in-domain, 26 out-of-domain).
2. Topic-isolated **`dev` / `val` / `test` splits** to prevent concept leakage between threshold calibration (`val`) and final held-out evaluation (`test`).
3. Realistic conversational, paraphrased, practical/error-oriented, multi-concept, and ambiguous developer queries (rather than documentation headings copied verbatim).
4. Complete relevant document sets $R(q)$ with graded relevance (`2` = primary doc, `1` = secondary supporting doc) verified against `data/index/metadata.json`.
5. Five distinct OOD subcategories to evaluate abstention rigorously.

## 2. Dataset Composition

- **Total Queries:** 260 (234 answerable in-domain, 26 unanswerable OOD)
- **Splits (Topic-Isolated by Document):**
  - `dev`: 63 queries
  - `val`: 64 queries (used for threshold calibration only)
  - `test`: 133 queries (strictly held-out final evaluation split)

### Category Distribution
| Category | Count | Share | Description |
|---|---:|---:|---|
| `paraphrased` | 78 | 30.0% | Conversational rewrites, synonyms, omitted tech names |
| `practical` | 60 | 23.1% | Implementation tasks and error-oriented scenarios |
| `factual` | 52 | 20.0% | Direct factual / API signature questions |
| `out_of_domain` | 26 | 10.0% | Unanswerable queries across 5 OOD subtypes |
| `ambiguous` | 22 | 8.5% | Underspecified queries testing retrieval robustness |
| `multi_concept` | 22 | 8.5% | Queries spanning multiple concepts or documents |

### Technology Distribution
| Technology | Total Queries | Notes |
|---|---:|---|
| `fastapi` | 30 | 29 in-domain + 1 related-unindexed OOD |
| `react` | 30 | 29 in-domain + 1 related-unindexed OOD |
| `django` | 30 | 29 in-domain + 1 related-unindexed OOD |
| `flask` | 30 | 29 in-domain + 1 related-unindexed OOD |
| `pydantic` | 30 | 29 in-domain + 1 related-unindexed OOD |
| `spring-boot` | 32 | 30 in-domain + 2 related/absent OOD |
| `nodejs` | 31 | 30 in-domain + 1 related-unindexed OOD |
| `go` | 30 | 29 in-domain + 1 related-unindexed OOD |
| `unknown` | 17 | Cross-domain / unsupported framework OOD |

### Out-of-Domain (OOD) Subtypes (26 queries)
1. `completely_unrelated` (8): Networking protocols (TCP/UDP), Fortran LAPACK, Kubernetes/ArgoCD, Qiskit, InnoDB B+ trees, LoRA fine-tuning, Terraform, CSS Grid.
2. `related_unindexed` (8): FastAPI WebSockets/OAuth2, Django REST Framework, React.memo/useCallback, Flask-SQLAlchemy, Go generics/context, Pydantic AWS Secrets Manager, Node.js cluster/Socket.IO.
3. `unsupported_framework` (5): Vue 3 Pinia, Rust Actix-web, Angular RxJS, Next.js App Router/Prisma, Ruby on Rails, Strawberry GraphQL.
4. `similar_terminology` (3): PostgreSQL MVCC, JVM G1GC tuning, Spring Security OAuth2 Resource Server.
5. `absent_detail` (2): Exact Tomcat 10.1 default thread pool size in Spring Boot 3.4, Python 3.15 exact release/EOL schedule.

## 3. Annotation Procedure & Provenance

- **Provenance:** `machine_assisted_and_verified` (`annotation_status: verified_against_indexed_metadata`).
- **Verification:** Every `expected_urls` entry and `expected_document_ids` hash was programmatically verified against `data/index/metadata.json` (46 documents, 2,455 chunks). Any query whose expected URL is absent from the index fails validation rather than being silently ignored.
- **Topic-Isolated Splitting:** For each technology, entire documentation pages were assigned exclusively to `dev`, `val`, or `test` (e.g., for FastAPI: `overview` & `first-steps` in `dev`; `path-params` in `val`; `body` & `handling-errors` in `test`).

## 4. Limitations & Potential Bias

- **Machine-assisted authorship:** Queries were authored with knowledge of the 46 indexed documentation pages rather than collected from an independent production query log. We explicitly disclose this and do not claim blind/unseen human authorship.
- **Corpus size constraint:** With 46 documents total (4–13 per technology), document-level retrieval operates over a compact, curated corpus rather than an open-web crawl.
- **OOD difficulty:** `related_unindexed` and `similar_terminology` OOD queries intentionally share vocabulary with indexed frameworks (e.g., "FastAPI WebSockets", "Spring Security OAuth2"), making them significantly harder for embedding similarity thresholds than completely unrelated queries.
