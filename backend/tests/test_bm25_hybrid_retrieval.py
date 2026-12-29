"""Unit and integration tests for BM25 lexical retrieval and Hybrid RRF fusion."""
import numpy as np
from unittest.mock import MagicMock
import pytest

from app.chunking.models import ChunkRecord
from app.retrieval.bm25 import BM25Index, tokenize_technical_text
from app.retrieval.service import RetrievalService


def _make_sample_chunks():
    return [
        ChunkRecord(
            chunk_id="c1",
            document_id="doc_node_esm",
            source_url="https://nodejs.org/docs/latest/api/esm.html",
            title="ECMAScript modules | Node.js",
            section_heading="ECMAScript modules",
            chunk_index=0,
            text="ERR_MODULE_NOT_FOUND occurs when Node.js cannot resolve an ESM import path in package.json.",
            char_count=90,
            technology="nodejs",
            doc_version="22.x",
        ),
        ChunkRecord(
            chunk_id="c2",
            document_id="doc_spring_ctrl",
            source_url="https://docs.spring.io/spring-boot/reference/web/servlet.html",
            title="Servlet Web Applications :: Spring Boot",
            section_heading="Spring Web MVC",
            chunk_index=0,
            text="Use @RestController and @GetMapping annotations to expose REST API endpoints in Spring Boot.",
            char_count=93,
            technology="spring-boot",
            doc_version="3.4",
        ),
        ChunkRecord(
            chunk_id="c3",
            document_id="doc_go_http",
            source_url="https://go.dev/doc/articles/wiki/",
            title="Writing Web Applications - Go",
            section_heading="Writing Web Applications",
            chunk_index=0,
            text="Register net/http handlers with http.HandleFunc and start the server using http.ListenAndServe.",
            char_count=95,
            technology="go",
            doc_version="1.24",
        ),
    ]


def test_tokenize_technical_text_preserves_and_splits_identifiers():
    tokens = tokenize_technical_text("Error ERR_MODULE_NOT_FOUND with http.createServer and @RestController")
    assert "err_module_not_found" in tokens
    assert "http.createserver" in tokens
    assert "createserver" in tokens
    assert "restcontroller" in tokens
    assert "and" not in tokens


def test_bm25_index_ranking_and_filtering():
    chunks = _make_sample_chunks()
    bm25 = BM25Index()
    bm25.build(chunks)

    hits = bm25.search("ERR_MODULE_NOT_FOUND package.json", top_k=3)
    assert len(hits) >= 1
    assert hits[0][0] == 0  # c1 is top hit

    # Restricted to spring-boot (index 1)
    filtered = bm25.search("RestController", top_k=3, allowed_indices={1})
    assert [idx for idx, _ in filtered] == [1]

    # Empty query
    assert bm25.search("", top_k=3) == []


def test_retrieval_service_bm25_and_hybrid_rrf():
    chunks = _make_sample_chunks()
    svc = RetrievalService()

    mock_store = MagicMock()
    mock_store.metadata = chunks
    mock_store.index = MagicMock()
    mock_store.index.ntotal = len(chunks)
    # FAISS returns c2 (idx 1) at rank 1 with score 0.72, c1 (idx 0) at rank 2 with score 0.55
    mock_store.index.search.return_value = (
        np.array([[0.72, 0.55, 0.20]], dtype=np.float32),
        np.array([[1, 0, 2]], dtype=np.int64),
    )
    svc.store = mock_store
    svc._is_loaded = True
    svc._bm25_built = False

    mock_embedder = MagicMock()
    mock_embedder.encode.return_value = np.ones((1, 384), dtype=np.float32)
    svc.embedder = mock_embedder

    # 1. BM25 mode
    bm25_res = svc.retrieve("ERR_MODULE_NOT_FOUND", top_k=2, retrieval_mode="bm25")
    assert len(bm25_res) == 1
    assert bm25_res[0].document_id == "doc_node_esm"

    # 2. Hybrid RRF mode
    hybrid_res, timings = svc.retrieve_with_stats(
        "ERR_MODULE_NOT_FOUND", top_k=3, min_score=0.30, retrieval_mode="hybrid", rrf_k=60
    )
    assert len(hybrid_res) >= 1
    # c1 gets rank 2 in semantic (1/62) + rank 1 in BM25 (1/61) > c2 rank 1 semantic only (1/61)
    assert hybrid_res[0].document_id == "doc_node_esm"
    assert "total_ms" in timings

    # 3. Hybrid OOD abstention: when max semantic score < threshold, hybrid abstains
    mock_store.index.search.return_value = (
        np.array([[0.22, 0.15, 0.10]], dtype=np.float32),
        np.array([[0, 1, 2]], dtype=np.int64),
    )
    ood_res = svc.retrieve("ERR_MODULE_NOT_FOUND", top_k=3, min_score=0.30, retrieval_mode="hybrid")
    assert ood_res == []

    # 4. Invalid mode and thresholds
    with pytest.raises(ValueError, match="Invalid retrieval_mode"):
        svc.retrieve("test", retrieval_mode="invalid_mode")
    with pytest.raises(ValueError, match="rrf_k"):
        svc.retrieve("test", retrieval_mode="hybrid", rrf_k=0)
    with pytest.raises(ValueError, match="min_score"):
        svc.retrieve("test", min_score=1.5)
    with pytest.raises(ValueError, match="bm25_min_score"):
        svc.retrieve("test", retrieval_mode="bm25", bm25_min_score=-0.1)


@pytest.mark.parametrize(
    "query",
    [
        "FastAPI Depends",
        "React useEffect cleanup",
        "Django get_object_or_404",
        "Python async await",
        "Flask request context",
        "Node.js process.env",
    ],
)
def test_bm25_technical_identifier_tokenization_and_scoring(query):
    tokens = tokenize_technical_text(query)
    assert len(tokens) >= 2
    chunk = ChunkRecord(
        chunk_id="tech_c1",
        document_id="doc_tech",
        source_url="https://example.dev/docs",
        title="Technical Reference",
        section_heading=query,
        chunk_index=0,
        text=f"Detailed documentation covering {query} and related patterns.",
        char_count=65,
        technology="fastapi",
        doc_version="0.115",
    )
    bm25 = BM25Index()
    bm25.build([chunk])
    hits = bm25.search(query, top_k=1)
    assert len(hits) == 1
    assert hits[0][0] == 0
    assert hits[0][1] > 0.0


def test_run_evaluation_with_bm25_hybrid_and_compare(tmp_path):
    import json
    from unittest.mock import patch
    from scripts.evaluate_retrieval import run_evaluation

    ds = [
        {
            "id": "q1",
            "query": "ERR_MODULE_NOT_FOUND in Node.js",
            "category": "practical",
            "technology": "nodejs",
            "split": "test",
            "answerable": True,
            "expected_document_ids": ["doc_node_esm"],
            "expected_urls": ["https://nodejs.org/docs/latest/api/esm.html"],
        },
        {
            "id": "q_ood",
            "query": "Quantum gate simulation",
            "category": "out_of_domain",
            "technology": "unknown",
            "split": "test",
            "answerable": False,
            "expected_document_ids": [],
            "expected_urls": [],
        },
    ]
    ds_path = tmp_path / "ds.json"
    ds_path.write_text(json.dumps(ds), encoding="utf-8")

    chunks = _make_sample_chunks()
    svc = RetrievalService()
    mock_store = MagicMock()
    mock_store.metadata = chunks
    mock_store.index = MagicMock()
    mock_store.index.ntotal = len(chunks)
    mock_store.manifest_path = str(tmp_path / "manifest.json")
    (tmp_path / "manifest.json").write_text(json.dumps({"dimension": 384, "vector_count": 3}), encoding="utf-8")
    def _fake_encode(texts, batch_size=1):
        if "Quantum" in texts[0]:
            return np.zeros((1, 384), dtype=np.float32)
        return np.ones((1, 384), dtype=np.float32)

    def _fake_search(qvec, k):
        if qvec[0][0] == 0.0:
            return (
                np.array([[0.15, 0.10, 0.05]], dtype=np.float32),
                np.array([[0, 1, 2]], dtype=np.int64),
            )
        return (
            np.array([[0.85, 0.25, 0.15]], dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.int64),
        )

    mock_store.index.search.side_effect = _fake_search
    svc.store = mock_store
    svc._is_loaded = True
    svc._bm25_built = False

    mock_embedder = MagicMock()
    mock_embedder.encode.side_effect = _fake_encode
    svc.embedder = mock_embedder

    out_bm25 = tmp_path / "res_bm25.json"
    out_hyb = tmp_path / "res_hyb.json"

    with patch("scripts.evaluate_retrieval.retrieval_service", svc):
        r1 = run_evaluation(
            dataset_path=str(ds_path),
            output_path=str(out_bm25),
            top_k=3,
            min_score=0.0,
            retrieval_backend="bm25",
            filter_mode="filtered",
            split="test",
            quiet=True,
        )
        r2 = run_evaluation(
            dataset_path=str(ds_path),
            output_path=str(out_hyb),
            top_k=3,
            min_score=0.30,
            retrieval_backend="hybrid",
            filter_mode="global",
            split="test",
            compare_path=str(out_bm25),
            quiet=True,
        )

    assert r1["summary"]["retrieval_quality"]["recall_at_1"] == 1.0
    assert r2["summary"]["retrieval_quality"]["recall_at_1"] == 1.0
    assert r2["summary"]["abstention_quality"]["ood_true_positive_rate"] == 1.0
