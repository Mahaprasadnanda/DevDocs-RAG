import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from app.main import app
from app.retrieval.service import IndexUnavailableError
from app.retrieval.models import RetrievalResult

client = TestClient(app)

@patch("app.api.routes.retrieve.retrieval_service")
def test_retrieve_endpoint_success(mock_service):
    mock_service.retrieve.return_value = [
        RetrievalResult(
            chunk_id="c1",
            text="text 1",
            source_url="http://a.com",
            document_id="d1",
            section_title="sec 1",
            score=0.9
        )
    ]
    
    response = client.post("/api/v1/retrieve/", json={"query": "test query", "top_k": 3})
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "test query"
    assert data["total_results"] == 1
    assert len(data["results"]) == 1
    assert data["results"][0]["chunk_id"] == "c1"

@patch("app.api.routes.retrieve.retrieval_service")
def test_retrieve_endpoint_default_top_k(mock_service):
    mock_service.retrieve.return_value = []
    
    response = client.post("/api/v1/retrieve/", json={"query": "test query"})
    assert response.status_code == 200
    mock_service.retrieve.assert_called_once_with("test query", 8)

@patch("app.api.routes.retrieve.retrieval_service")
def test_retrieve_endpoint_empty_query(mock_service):
    response = client.post("/api/v1/retrieve/", json={"query": "   ", "top_k": 3})
    assert response.status_code == 422
    assert "empty" in response.json()["detail"].lower()

@patch("app.api.routes.retrieve.retrieval_service")
def test_retrieve_endpoint_invalid_top_k(mock_service):
    response = client.post("/api/v1/retrieve/", json={"query": "test", "top_k": 0})
    assert response.status_code == 422
    
    response = client.post("/api/v1/retrieve/", json={"query": "test", "top_k": -5})
    assert response.status_code == 422
    
    response = client.post("/api/v1/retrieve/", json={"query": "test", "top_k": "invalid"})
    assert response.status_code == 422

@patch("app.api.routes.retrieve.retrieval_service")
def test_retrieve_endpoint_index_unavailable(mock_service):
    mock_service.retrieve.side_effect = IndexUnavailableError("Index not found.")
    
    response = client.post("/api/v1/retrieve/", json={"query": "test"})
    assert response.status_code == 503
    assert response.json()["detail"] == "Index not found."

@patch("app.api.routes.retrieve.retrieval_service")
def test_retrieve_endpoint_internal_error(mock_service):
    mock_service.retrieve.side_effect = RuntimeError("Something bad happened.")
    
    response = client.post("/api/v1/retrieve/", json={"query": "test"})
    assert response.status_code == 500
    assert response.json()["detail"] == "An internal server error occurred."

@patch("app.api.routes.retrieve.retrieval_service")
def test_retrieve_endpoint_with_min_score(mock_service):
    mock_service.retrieve.return_value = []

    response = client.post("/api/v1/retrieve/", json={"query": "test", "top_k": 4, "min_score": 0.50})
    assert response.status_code == 200
    mock_service.retrieve.assert_called_once_with("test", top_k=4, min_score=0.50)


@patch("app.api.routes.retrieve.retrieval_service")
def test_retrieve_endpoint_bm25_and_hybrid_modes(mock_service):
    mock_service.retrieve.return_value = [
        RetrievalResult(
            chunk_id="c1",
            text="BM25/Hybrid content",
            source_url="https://fastapi.tiangolo.com/",
            document_id="doc1",
            score=0.032,
            technology="fastapi",
        )
    ]

    # BM25 mode
    res_bm25 = client.post(
        "/api/v1/retrieve/",
        json={"query": "FastAPI Depends", "top_k": 5, "retrieval_mode": "bm25", "bm25_min_score": 1.2},
    )
    assert res_bm25.status_code == 200
    data_bm25 = res_bm25.json()
    assert data_bm25["retrieval_mode"] == "bm25"
    assert data_bm25["total_results"] == 1
    mock_service.retrieve.assert_called_with(
        "FastAPI Depends", top_k=5, retrieval_mode="bm25", rrf_k=60, bm25_min_score=1.2
    )

    # Hybrid mode with custom rrf_k
    res_hybrid = client.post(
        "/api/v1/retrieve/",
        json={"query": "FastAPI Depends", "top_k": 5, "retrieval_mode": "hybrid", "rrf_k": 40, "min_score": 0.35},
    )
    assert res_hybrid.status_code == 200
    data_hybrid = res_hybrid.json()
    assert data_hybrid["retrieval_mode"] == "hybrid"
    mock_service.retrieve.assert_called_with(
        "FastAPI Depends", top_k=5, min_score=0.35, retrieval_mode="hybrid", rrf_k=40
    )


def test_retrieve_endpoint_invalid_mode_and_rrf_k():
    res_bad_mode = client.post(
        "/api/v1/retrieve/",
        json={"query": "test", "retrieval_mode": "dense_only"},
    )
    assert res_bad_mode.status_code == 422

    res_bad_rrf = client.post(
        "/api/v1/retrieve/",
        json={"query": "test", "retrieval_mode": "hybrid", "rrf_k": 0},
    )
    assert res_bad_rrf.status_code == 422
