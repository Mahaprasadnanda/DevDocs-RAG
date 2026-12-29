"""Unit and validation tests for retrieval evaluation metrics and benchmark datasets."""
import json
import math
from pathlib import Path
import pytest

from app.retrieval.metrics import (
    build_url_to_doc_id_map,
    compute_hit_rate_at_k,
    compute_ndcg_at_k,
    compute_ood_metrics,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    deduplicate_retrieved_docs,
    normalize_url,
    resolve_relevant_doc_ids,
    validate_dataset_ground_truth,
)


def test_recall_vs_hit_rate_multiple_relevant_docs():
    # R(q) has 2 relevant documents; top-1 contains only doc_a, top-3 contains doc_a and doc_b
    relevant = {"doc_a", "doc_b"}
    retrieved = ["doc_a", "doc_x", "doc_b", "doc_y"]

    assert compute_recall_at_k(relevant, retrieved, 1) == pytest.approx(0.5)
    assert compute_hit_rate_at_k(relevant, retrieved, 1) == pytest.approx(1.0)
    assert compute_recall_at_k(relevant, retrieved, 3) == pytest.approx(1.0)
    assert compute_hit_rate_at_k(relevant, retrieved, 3) == pytest.approx(1.0)


def test_recall_and_hit_rate_outside_top_k():
    relevant = {"doc_target"}
    retrieved = ["d1", "d2", "d3", "d4", "d5", "doc_target"]

    assert compute_recall_at_k(relevant, retrieved, 5) == 0.0
    assert compute_hit_rate_at_k(relevant, retrieved, 5) == 0.0
    assert compute_recall_at_k(relevant, retrieved, 6) == 1.0


def test_precision_at_k_fixed_and_normalized():
    relevant = {"doc_a", "doc_b"}
    retrieved = ["doc_a", "doc_x"]  # Only 2 docs retrieved, K=5

    # Fixed-K denominator: 1 / 5 = 0.2
    assert compute_precision_at_k(relevant, retrieved, 5, normalize_by_retrieved=False) == pytest.approx(0.2)
    # Retrieved-normalized denominator: 1 / 2 = 0.5
    assert compute_precision_at_k(relevant, retrieved, 5, normalize_by_retrieved=True) == pytest.approx(0.5)
    # Empty retrieved
    assert compute_precision_at_k(relevant, [], 5, normalize_by_retrieved=True) == 0.0
    assert compute_precision_at_k(relevant, [], 5, normalize_by_retrieved=False) == 0.0


def test_reciprocal_rank():
    relevant = {"doc_b", "doc_c"}
    assert compute_reciprocal_rank(relevant, ["doc_a", "doc_b", "doc_c"]) == (pytest.approx(0.5), 2)
    assert compute_reciprocal_rank(relevant, ["doc_c", "doc_a"]) == (pytest.approx(1.0), 1)
    assert compute_reciprocal_rank(relevant, ["doc_x", "doc_y"]) == (0.0, None)
    assert compute_reciprocal_rank(set(), ["doc_a"]) == (0.0, None)


def test_ndcg_at_k_hand_calculated_binary_and_graded():
    # Binary relevance: doc_2 is relevant (rel=1) at rank 2, doc_1 irrelevant
    grades_bin = {"doc_2": 1.0}
    retrieved = ["doc_1", "doc_2", "doc_3"]
    # DCG@3 = (2^1 - 1)/log2(3), IDCG@3 = (2^1 - 1)/log2(2) = 1.0
    expected_bin = (1.0 / math.log2(3)) / 1.0
    assert compute_ndcg_at_k(grades_bin, retrieved, 3) == pytest.approx(expected_bin, rel=1e-6)

    # Graded relevance: doc_a=2, doc_b=1; retrieved=[doc_b, doc_a]
    grades = {"doc_a": 2.0, "doc_b": 1.0}
    retrieved_graded = ["doc_b", "doc_a"]
    dcg = (2**1 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert compute_ndcg_at_k(grades, retrieved_graded, 2) == pytest.approx(dcg / idcg, rel=1e-6)


def test_deduplicate_retrieved_docs_preserves_first_rank():
    items = [
        {"document_id": "d1", "source_url": "https://a.dev/1", "score": 0.9},
        {"document_id": "d1", "source_url": "https://a.dev/1", "score": 0.85},
        {"document_id": "d2", "source_url": "https://a.dev/2", "score": 0.80},
    ]
    deduped = deduplicate_retrieved_docs(items)
    assert [d["document_id"] for d in deduped] == ["d1", "d2"]
    assert deduped[0]["score"] == 0.9


def test_resolve_relevant_doc_ids_edge_cases():
    url_map = {
        normalize_url("https://fastapi.tiangolo.com/tutorial/body/"): {"doc_body"},
    }
    # Duplicate doc_ids, missing URL, plus valid doc_id + URL
    rel_ids, grades, warnings = resolve_relevant_doc_ids(
        expected_doc_ids=["doc_extra", "doc_extra"],
        expected_urls=[
            "https://fastapi.tiangolo.com/tutorial/body",
            "https://nonexistent.example.com/missing",
        ],
        url_to_doc_ids=url_map,
    )
    assert rel_ids == {"doc_extra", "doc_body"}
    assert grades == {"doc_extra": 1.0, "doc_body": 1.0}
    assert any("Duplicate entries" in w for w in warnings)
    assert any("not found in index" in w for w in warnings)


def test_compute_ood_metrics_confusion_matrix():
    # 10 OOD (7 abstained TP, 3 answered FN), 20 In-Domain (18 answered TN, 2 abstained FP)
    res = compute_ood_metrics(tp=7, fp=2, tn=18, fn=3)
    assert res["ood_true_positive_rate"] == pytest.approx(0.7)
    assert res["ood_false_positive_rate"] == pytest.approx(0.1)
    assert res["in_domain_false_rejection_rate"] == pytest.approx(0.1)
    assert res["ood_precision"] == pytest.approx(7 / 9, abs=1e-4)
    assert res["abstention_accuracy"] == pytest.approx(25 / 30, abs=1e-4)
    assert res["confusion_matrix"] == {
        "tp_ood_abstained": 7,
        "fn_ood_answered": 3,
        "tn_indomain_answered": 18,
        "fp_indomain_abstained": 2,
    }


def test_validate_dataset_ground_truth_flags_empty_and_missing():
    ds = [
        {"id": "q1", "answerable": True, "expected_document_ids": [], "expected_urls": []},
        {"id": "q2", "answerable": False, "expected_document_ids": ["d1"], "expected_urls": []},
    ]
    report = validate_dataset_ground_truth(ds, url_to_doc_ids={})
    assert report["invalid_answerable"] == 1
    assert report["valid_answerable"] == 0
    assert report["issue_count"] == 2


def test_benchmark_v2_dataset_integrity():
    ds_path = Path(__file__).resolve().parent.parent / "data" / "eval" / "benchmark_dataset_v2.json"
    assert ds_path.exists()
    with open(ds_path, "r", encoding="utf-8") as f:
        ds = json.load(f)

    assert len(ds) >= 250
    ids = [item["id"] for item in ds]
    assert len(ids) == len(set(ids)), "Duplicate query IDs found"

    splits = {item["split"] for item in ds}
    assert splits == {"dev", "val", "test"}

    for item in ds:
        if item["answerable"]:
            assert len(item["expected_document_ids"]) >= 1
            assert len(item["expected_urls"]) >= 1
        else:
            assert item["expected_document_ids"] == []
            assert item["expected_urls"] == []

    # Strictly enforce zero cross-split document or canonical URL leakage
    gt = validate_dataset_ground_truth(ds, check_splits=True, raise_on_leakage=True)
    assert gt["leaked_document_ids"] == {}
    assert gt["leaked_urls"] == {}
    assert gt["duplicate_query_ids"] == []


def test_validate_dataset_ground_truth_fails_loudly_on_leakage():
    leaked_ds = [
        {
            "id": "q1",
            "query": "First query",
            "category": "factual",
            "split": "val",
            "answerable": True,
            "expected_document_ids": ["doc_shared"],
            "expected_urls": ["https://react.dev/reference/react/useState"],
        },
        {
            "id": "q2",
            "query": "Second query",
            "category": "factual",
            "split": "test",
            "answerable": True,
            "expected_document_ids": ["doc_shared"],
            "expected_urls": ["https://react.dev/reference/react/useState/"],
        },
    ]
    with pytest.raises(ValueError, match="leakage"):
        validate_dataset_ground_truth(leaked_ds, check_splits=True, raise_on_leakage=True)


@pytest.mark.parametrize(
    "bad_dataset",
    [
        # Invalid split name
        [{"id": "q1", "query": "Valid?", "category": "factual", "split": "train", "answerable": True, "expected_document_ids": ["d1"]}],
        # Empty query
        [{"id": "q1", "query": "   ", "category": "factual", "split": "test", "answerable": True, "expected_document_ids": ["d1"]}],
        # Duplicate query ID
        [
            {"id": "dup", "query": "Q1?", "category": "factual", "split": "dev", "answerable": True, "expected_document_ids": ["d1"]},
            {"id": "dup", "query": "Q2?", "category": "factual", "split": "test", "answerable": True, "expected_document_ids": ["d2"]},
        ],
        # Invalid OOD label: out_of_domain marked answerable=True
        [{"id": "q1", "query": "OOD?", "category": "out_of_domain", "split": "test", "answerable": True, "expected_document_ids": ["d1"]}],
        # Invalid OOD label: non-OOD marked answerable=False
        [{"id": "q1", "query": "In?", "category": "factual", "split": "test", "answerable": False, "expected_document_ids": []}],
        # Invalid answerable record: empty R(q)
        [{"id": "q1", "query": "Empty GT?", "category": "factual", "split": "test", "answerable": True, "expected_document_ids": [], "expected_urls": []}],
        # Unanswerable query with non-empty expected docs
        [{"id": "q1", "query": "OOD?", "category": "out_of_domain", "split": "test", "answerable": False, "expected_document_ids": ["d1"]}],
    ],
)
def test_validate_dataset_ground_truth_strict_failures(bad_dataset):
    with pytest.raises(ValueError, match="Dataset integrity/leakage failure"):
        validate_dataset_ground_truth(bad_dataset, check_splits=True, strict=True)


def test_validate_dataset_ground_truth_strict_unresolved_url():
    ds = [
        {
            "id": "q1",
            "query": "Missing URL?",
            "category": "factual",
            "split": "test",
            "answerable": True,
            "expected_document_ids": [],
            "expected_urls": ["https://example.dev/does-not-exist"],
        }
    ]
    with pytest.raises(ValueError, match="Dataset integrity/leakage failure"):
        validate_dataset_ground_truth(ds, url_to_doc_ids={}, check_splits=True, strict=True)
