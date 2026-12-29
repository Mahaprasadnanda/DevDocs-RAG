# DevDocs RAG Benchmark Dataset v2 (`benchmark_dataset_v2.json`)

> Auto-generated from `benchmark_dataset_v2.json` by `backend/scripts/generate_dataset_docs.py`.

## 1. Overview & Integrity

- **Dataset SHA-256:** `0537fc9efbbb58f85e02bd9f9324f0e76bb0057c126642166c344656cf5f0318`
- **Total Queries:** 260 (234 answerable in-domain, 26 unanswerable OOD)
- **Cross-Split Document Leakage:** 0 leaked `document_id`s, 0 leaked canonical URLs (strictly 1:1 document-to-split isolation verified)

### Split Distribution (Document-Isolated)
| Split | Queries | Share | Purpose |
|---|---:|---:|---|
| `dev` | 63 | 24.2% | Development & error analysis |
| `val` | 64 | 24.6% | Threshold calibration only |
| `test` | 133 | 51.2% | Strictly held-out final evaluation |

## 2. Category Distribution
| Category | Count | Share |
|---|---:|---:|
| `paraphrased` | 78 | 30.0% |
| `practical` | 60 | 23.1% |
| `factual` | 52 | 20.0% |
| `out_of_domain` | 26 | 10.0% |
| `ambiguous` | 22 | 8.5% |
| `multi_concept` | 22 | 8.5% |

## 3. Technology Distribution
| Technology | Count |
|---|---:|
| `django` | 30 |
| `fastapi` | 30 |
| `flask` | 30 |
| `go` | 30 |
| `nodejs` | 31 |
| `pydantic` | 30 |
| `react` | 30 |
| `spring-boot` | 32 |
| `unknown` | 17 |

## 4. Out-of-Domain (OOD) Subtype Breakdown (26 queries)
| OOD Subtype | Count |
|---|---:|
| `completely_unrelated` | 8 |
| `related_unindexed` | 7 |
| `unsupported_framework` | 6 |
| `similar_terminology` | 3 |
| `absent_detail` | 2 |

## 5. Limitations & Provenance
- **Provenance:** `machine_assisted_and_verified` (`verified_against_indexed_metadata`).
- **Authorship Disclosure:** Queries were authored with knowledge of the 46 indexed documentation pages rather than collected from an external production query log.
- **Corpus Size:** 46 curated official pages (2,455 chunks) across 8 technologies; `related_unindexed` and `similar_terminology` OOD queries intentionally share framework vocabulary with indexed pages.
