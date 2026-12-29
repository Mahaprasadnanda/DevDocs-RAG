"""
Reproducible Retrieval & OOD Evaluation Benchmark CLI for DevDocs RAG.

Computes document-level Recall@K, HitRate@K, Precision@K, MRR, nDCG@K,
and Out-of-Domain (OOD) abstention metrics across semantic, BM25, and hybrid backends.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure backend root is on sys.path
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from app.core.config import settings
from app.retrieval.metrics import (
    build_url_to_doc_id_map,
    compute_hit_rate_at_k,
    compute_ndcg_at_k,
    compute_ood_metrics,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    deduplicate_retrieved_docs,
    resolve_relevant_doc_ids,
    validate_dataset_ground_truth,
)
from app.retrieval.service import retrieval_service


def calculate_percentile(values: List[float], percentile: float) -> float:
    """Calculate the given percentile (0 to 100) from a list of floats."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (percentile / 100.0)
    f = int(k)
    c = f + 1
    if c < len(sorted_vals):
        return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])
    return sorted_vals[f]


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(backend_root.parent),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _is_git_working_tree_clean() -> Optional[bool]:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(backend_root.parent),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return len(out.strip()) == 0
    except Exception:
        return None


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _execute_retrieval(
    query: str,
    top_k: int,
    min_score: Optional[float],
    technology: Optional[str],
    retrieval_mode: str,
    rrf_k: int,
    bm25_min_score: Optional[float] = None,
) -> Tuple[List[Any], Dict[str, float]]:
    """Invoke retrieval_service, supporting both real RetrievalService and test mocks."""
    if hasattr(retrieval_service, "retrieve_with_stats"):
        res = retrieval_service.retrieve_with_stats(
            query=query,
            top_k=top_k,
            min_score=min_score,
            technology=technology,
            retrieval_mode=retrieval_mode,
            rrf_k=rrf_k,
            bm25_min_score=bm25_min_score,
        )
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
            return res

    t0 = time.perf_counter()
    kwargs: Dict[str, Any] = {"top_k": top_k, "min_score": min_score}
    if technology is not None:
        kwargs["technology"] = technology
    results = retrieval_service.retrieve(query, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results, {"embed_ms": 0.0, "search_ms": 0.0, "total_ms": round(elapsed_ms, 3)}


def _aggregate_group_metrics(group_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate retrieval and OOD metrics for a list of per-query result dicts."""
    in_domain = [q for q in group_items if q["answerable"] and not q.get("invalid_ground_truth")]
    ood = [q for q in group_items if not q["answerable"]]
    n_in = len(in_domain)

    def _mean(key: str) -> Optional[float]:
        if n_in == 0:
            return None
        return round(sum(q[key] for q in in_domain) / n_in, 4)

    tp = sum(1 for q in ood if q.get("abstained_correctly"))
    fn = len(ood) - tp
    fp = sum(1 for q in in_domain if q["chunks_retrieved"] == 0)
    tn = n_in - fp
    ood_stats = compute_ood_metrics(tp=tp, fp=fp, tn=tn, fn=fn)

    return {
        "queries": len(group_items),
        "in_domain_queries": n_in,
        "out_of_domain_queries": len(ood),
        "recall_at_1": _mean("recall_at_1"),
        "recall_at_3": _mean("recall_at_3"),
        "recall_at_5": _mean("recall_at_5"),
        "hit_rate_at_1": _mean("hit_rate_at_1"),
        "hit_rate_at_3": _mean("hit_rate_at_3"),
        "hit_rate_at_5": _mean("hit_rate_at_5"),
        "precision_at_1": _mean("precision_at_1"),
        "precision_at_3": _mean("precision_at_3"),
        "precision_at_5": _mean("precision_at_5"),
        "mrr": _mean("reciprocal_rank"),
        "ndcg_at_1": _mean("ndcg_at_1"),
        "ndcg_at_3": _mean("ndcg_at_3"),
        "ndcg_at_5": _mean("ndcg_at_5"),
        "abstention_rate": ood_stats["abstention_rate"] if ood else None,
        "in_domain_false_rejection_rate": ood_stats["in_domain_false_rejection_rate"] if n_in > 0 else None,
    }


def run_evaluation(
    dataset_path: str = "data/eval/retrieval_eval_dataset.json",
    output_path: str = "data/eval/retrieval_eval_results.json",
    top_k: int = 8,
    min_score: Optional[float] = None,
    retrieval_backend: str = "semantic",
    filter_mode: str = "global",
    split: str = "all",
    rrf_k: int = 60,
    compare_path: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    dataset_file = Path(dataset_path)
    if not dataset_file.is_absolute():
        dataset_file = backend_root / dataset_path

    if not dataset_file.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at: {dataset_file}")

    with open(dataset_file, "r", encoding="utf-8") as f:
        raw_dataset = json.load(f)

    if split != "all":
        dataset = [item for item in raw_dataset if item.get("split") == split]
        if not dataset:
            raise ValueError(f"No queries found for split='{split}' in {dataset_file}")
    else:
        dataset = raw_dataset

    git_sha_at_start = _get_git_sha()
    git_clean_at_start = _is_git_working_tree_clean()

    effective_min_score = min_score if min_score is not None else settings.RETRIEVAL_MIN_SCORE
    effective_bm25_min_score = (
        min_score if (retrieval_backend == "bm25" and min_score is not None) else 0.0
    )

    # Load index and build URL -> document_id mapping
    retrieval_service._ensure_loaded()
    metadata_list = getattr(retrieval_service.store, "metadata", []) or []
    url_to_doc_ids = build_url_to_doc_id_map(metadata_list)

    manifest_path = Path(retrieval_service.store.manifest_path)
    index_manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as mf:
            index_manifest = json.load(mf)

    has_splits = any("split" in item for item in raw_dataset)
    if has_splits:
        validate_dataset_ground_truth(
            raw_dataset,
            url_to_doc_ids=url_to_doc_ids,
            check_splits=True,
            raise_on_leakage=True,
        )

    gt_validation = validate_dataset_ground_truth(dataset, url_to_doc_ids=url_to_doc_ids, check_splits=has_splits)

    if not quiet:
        print("=" * 80)
        print("           DevDocs RAG — Retrieval & OOD Evaluation Benchmark")
        print("=" * 80)
        print(f"Dataset:        {dataset_file} (split={split}, N={len(dataset)})")
        print(f"Backend:        {retrieval_backend} (rrf_k={rrf_k}) | Filter mode: {filter_mode}")
        print(f"Top-K:          {top_k} | Min Score: {effective_min_score}")
        print(f"Embed Model:    {settings.EMBEDDING_MODEL_NAME}")
        print("-" * 80)

    query_results: List[Dict[str, Any]] = []
    e2e_latencies: List[float] = []
    embed_latencies: List[float] = []
    search_latencies: List[float] = []

    for item in dataset:
        qid = item["id"]
        query = item["query"]
        category = item.get("category", "general")
        tech = item.get("technology", "unknown")
        is_answerable = bool(item.get("answerable", True))

        relevant_doc_ids, relevance_grades, gt_warnings = resolve_relevant_doc_ids(
            expected_doc_ids=item.get("expected_document_ids"),
            expected_urls=item.get("expected_urls"),
            url_to_doc_ids=url_to_doc_ids,
            relevance_grades=item.get("relevance_grades"),
        )
        invalid_gt = is_answerable and len(relevant_doc_ids) == 0

        # Determine technology filter argument based on filter_mode
        tech_arg: Optional[str] = None
        if filter_mode == "filtered":
            if tech and tech not in ("unknown", "cross-tech", "auto"):
                tech_arg = tech
        elif filter_mode == "auto":
            tech_arg = "auto"

        retrieved_chunks, timings = _execute_retrieval(
            query=query,
            top_k=top_k,
            min_score=effective_min_score if retrieval_backend != "bm25" else None,
            technology=tech_arg,
            retrieval_mode=retrieval_backend,
            rrf_k=rrf_k,
            bm25_min_score=effective_bm25_min_score if retrieval_backend in ("bm25", "hybrid") else None,
        )

        e2e_latencies.append(timings["total_ms"])
        embed_latencies.append(timings["embed_ms"])
        search_latencies.append(timings["search_ms"])

        unique_docs = deduplicate_retrieved_docs(retrieved_chunks)
        retrieved_doc_ids = [d["document_id"] for d in unique_docs]

        rr, first_rank = compute_reciprocal_rank(relevant_doc_ids, retrieved_doc_ids)

        q_res: Dict[str, Any] = {
            "id": qid,
            "query": query,
            "technology": tech,
            "category": category,
            "split": item.get("split", "all"),
            "answerable": is_answerable,
            "invalid_ground_truth": invalid_gt,
            "ground_truth_warnings": gt_warnings,
            "relevant_doc_count": len(relevant_doc_ids),
            "latency_ms": round(timings["total_ms"], 2),
            "embed_ms": round(timings["embed_ms"], 2),
            "search_ms": round(timings["search_ms"], 2),
            "chunks_retrieved": len(retrieved_chunks),
            "unique_docs_retrieved": len(unique_docs),
            "top_doc_score": retrieved_chunks[0].score if retrieved_chunks else None,
            "first_relevant_rank": first_rank,
            "retrieved_docs": retrieved_doc_ids,
        }

        if is_answerable:
            q_res["recall_at_1"] = round(compute_recall_at_k(relevant_doc_ids, retrieved_doc_ids, 1), 4)
            q_res["recall_at_3"] = round(compute_recall_at_k(relevant_doc_ids, retrieved_doc_ids, 3), 4)
            q_res["recall_at_5"] = round(compute_recall_at_k(relevant_doc_ids, retrieved_doc_ids, 5), 4)
            q_res["hit_rate_at_1"] = compute_hit_rate_at_k(relevant_doc_ids, retrieved_doc_ids, 1)
            q_res["hit_rate_at_3"] = compute_hit_rate_at_k(relevant_doc_ids, retrieved_doc_ids, 3)
            q_res["hit_rate_at_5"] = compute_hit_rate_at_k(relevant_doc_ids, retrieved_doc_ids, 5)
            q_res["precision_at_1"] = round(compute_precision_at_k(relevant_doc_ids, retrieved_doc_ids, 1), 4)
            q_res["precision_at_3"] = round(compute_precision_at_k(relevant_doc_ids, retrieved_doc_ids, 3), 4)
            q_res["precision_at_5"] = round(compute_precision_at_k(relevant_doc_ids, retrieved_doc_ids, 5), 4)
            q_res["precision_at_5_norm"] = round(
                compute_precision_at_k(relevant_doc_ids, retrieved_doc_ids, 5, normalize_by_retrieved=True), 4
            )
            q_res["reciprocal_rank"] = round(rr, 4)
            q_res["ndcg_at_1"] = round(compute_ndcg_at_k(relevance_grades, retrieved_doc_ids, 1), 4)
            q_res["ndcg_at_3"] = round(compute_ndcg_at_k(relevance_grades, retrieved_doc_ids, 3), 4)
            q_res["ndcg_at_5"] = round(compute_ndcg_at_k(relevance_grades, retrieved_doc_ids, 5), 4)
        else:
            q_res["abstained_correctly"] = len(retrieved_chunks) == 0

        query_results.append(q_res)

    overall = _aggregate_group_metrics(query_results)
    valid_in_domain = [q for q in query_results if q["answerable"] and not q["invalid_ground_truth"]]
    ood_queries = [q for q in query_results if not q["answerable"]]

    tp = sum(1 for q in ood_queries if q.get("abstained_correctly"))
    fn = len(ood_queries) - tp
    fp = sum(1 for q in valid_in_domain if q["chunks_retrieved"] == 0)
    tn = len(valid_in_domain) - fp
    ood_metrics = compute_ood_metrics(tp=tp, fp=fp, tn=tn, fn=fn)

    # Group by technology and category
    by_tech: Dict[str, Any] = {}
    for tech_key in sorted({q["technology"] for q in query_results}):
        by_tech[tech_key] = _aggregate_group_metrics([q for q in query_results if q["technology"] == tech_key])

    by_category: Dict[str, Any] = {}
    for cat_key in sorted({q["category"] for q in query_results}):
        by_category[cat_key] = _aggregate_group_metrics([q for q in query_results if q["category"] == cat_key])

    # Index disk usage
    index_files = {}
    total_index_bytes = 0
    index_dir_path = Path(settings.INDEX_OUTPUT_DIR)
    if not index_dir_path.is_absolute():
        index_dir_path = backend_root / settings.INDEX_OUTPUT_DIR
    if index_dir_path.exists():
        for f_path in index_dir_path.iterdir():
            if f_path.is_file():
                sz = f_path.stat().st_size
                index_files[f_path.name] = sz
                total_index_bytes += sz

    summary: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit_sha": git_sha_at_start,
        "git_working_tree_clean": git_clean_at_start,
        "python_version": platform.python_version(),
        "dataset_path": str(dataset_file),
        "dataset_sha256": _compute_file_sha256(dataset_file),
        "split": split,
        "dataset_size": len(dataset),
        "in_domain_queries": len(valid_in_domain),
        "out_of_domain_queries": len(ood_queries),
        "retrieval_parameters": {
            "backend": retrieval_backend,
            "filter_mode": filter_mode,
            "rrf_k": rrf_k if retrieval_backend == "hybrid" else None,
            "top_k": top_k,
            "semantic_min_score": effective_min_score if retrieval_backend in ("semantic", "hybrid") else None,
            "bm25_min_score": effective_bm25_min_score if retrieval_backend in ("bm25", "hybrid") else None,
            "min_score": effective_min_score if retrieval_backend in ("semantic", "hybrid") else None,
            "metric_level": "document-level (deduplicated chunks)",
            "precision_denominator": "fixed K",
        },
        "ground_truth_validation": {
            "valid_answerable": gt_validation["valid_answerable"],
            "invalid_answerable": gt_validation["invalid_answerable"],
            "valid_ood": gt_validation["valid_ood"],
            "issue_count": gt_validation["issue_count"],
        },
        "retrieval_quality": {
            "recall_at_1": overall["recall_at_1"] or 0.0,
            "recall_at_3": overall["recall_at_3"] or 0.0,
            "recall_at_5": overall["recall_at_5"] or 0.0,
            "hit_rate_at_1": overall["hit_rate_at_1"] or 0.0,
            "hit_rate_at_3": overall["hit_rate_at_3"] or 0.0,
            "hit_rate_at_5": overall["hit_rate_at_5"] or 0.0,
            "precision_at_1": overall["precision_at_1"] or 0.0,
            "precision_at_3": overall["precision_at_3"] or 0.0,
            "precision_at_5": overall["precision_at_5"] or 0.0,
            "mean_reciprocal_rank_mrr": overall["mrr"] or 0.0,
            "ndcg_at_1": overall["ndcg_at_1"] or 0.0,
            "ndcg_at_3": overall["ndcg_at_3"] or 0.0,
            "ndcg_at_5": overall["ndcg_at_5"] or 0.0,
        },
        "abstention_quality": ood_metrics,
        "by_technology": by_tech,
        "by_category": by_category,
        "latency_ms": {
            "end_to_end": {
                "mean": round(sum(e2e_latencies) / len(e2e_latencies), 2) if e2e_latencies else 0.0,
                "median_p50": round(calculate_percentile(e2e_latencies, 50), 2),
                "p95": round(calculate_percentile(e2e_latencies, 95), 2),
            },
            "embedding_only": {
                "median_p50": round(calculate_percentile(embed_latencies, 50), 2),
                "p95": round(calculate_percentile(embed_latencies, 95), 2),
            },
            "search_only": {
                "median_p50": round(calculate_percentile(search_latencies, 50), 2),
                "p95": round(calculate_percentile(search_latencies, 95), 2),
            },
        },
        "index_statistics": {
            "model_name": settings.EMBEDDING_MODEL_NAME,
            "vector_dimension": index_manifest.get("dimension", 384),
            "total_vectors": index_manifest.get("vector_count", len(metadata_list)),
            "technologies": index_manifest.get("technologies", []),
            "index_disk_bytes": total_index_bytes,
            "index_files": index_files,
        },
    }

    results_data = {"summary": summary, "query_results": query_results}

    output_file = Path(output_path)
    if not output_file.is_absolute():
        output_file = backend_root / output_path
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)

    if not quiet:
        rq = summary["retrieval_quality"]
        aq = summary["abstention_quality"]
        print(f"In-Domain Queries: {len(valid_in_domain)} (Invalid GT: {gt_validation['invalid_answerable']}) | OOD Queries: {len(ood_queries)}")
        print(f"Document Recall@1 / @3 / @5 : {rq['recall_at_1']*100:6.2f}% / {rq['recall_at_3']*100:6.2f}% / {rq['recall_at_5']*100:6.2f}%")
        print(f"Hit Rate@1        / @3 / @5 : {rq['hit_rate_at_1']*100:6.2f}% / {rq['hit_rate_at_3']*100:6.2f}% / {rq['hit_rate_at_5']*100:6.2f}%")
        print(f"Precision@1       / @3 / @5 : {rq['precision_at_1']*100:6.2f}% / {rq['precision_at_3']*100:6.2f}% / {rq['precision_at_5']*100:6.2f}%")
        print(f"MRR                         : {rq['mean_reciprocal_rank_mrr']:.4f}")
        print(f"nDCG@1            / @3 / @5 : {rq['ndcg_at_1']:.4f} / {rq['ndcg_at_3']:.4f} / {rq['ndcg_at_5']:.4f}")
        print(f"OOD TPR (Recall) / FPR      : {aq['ood_true_positive_rate']*100:6.2f}% / {aq['ood_false_positive_rate']*100:6.2f}% | OOD F1: {aq['ood_f1']:.4f}")
        print(f"E2E Latency (p50 / p95)     : {summary['latency_ms']['end_to_end']['median_p50']:.2f} ms / {summary['latency_ms']['end_to_end']['p95']:.2f} ms")
        print(f"Saved results to: {output_file}")

        if compare_path:
            cmp_file = Path(compare_path)
            if not cmp_file.is_absolute():
                cmp_file = backend_root / compare_path
            if cmp_file.exists():
                with open(cmp_file, "r", encoding="utf-8") as cf:
                    base = json.load(cf).get("summary", {}).get("retrieval_quality", {})
                print("-" * 80)
                print("COMPARISON VS BASELINE:")
                for k in ("recall_at_1", "recall_at_3", "recall_at_5", "hit_rate_at_5", "mean_reciprocal_rank_mrr", "ndcg_at_5"):
                    if k in base:
                        diff = rq.get(k, 0.0) - base[k]
                        print(f"  {k:<28}: {base[k]:.4f} -> {rq.get(k, 0.0):.4f} ({diff:+.4f})")
        print("=" * 80)

    return results_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DevDocs RAG retrieval & OOD quality.")
    parser.add_argument("--dataset", default="data/eval/retrieval_eval_dataset.json", help="Path to evaluation dataset JSON")
    parser.add_argument("--output", default="data/eval/retrieval_eval_results.json", help="Path to save evaluation results JSON")
    parser.add_argument("--top-k", type=int, default=8, help="Number of chunks to retrieve")
    parser.add_argument("--min-score", type=float, default=None, help="Relevance score threshold")
    parser.add_argument("--backend", choices=["semantic", "bm25", "hybrid"], default="semantic", help="Retrieval backend")
    parser.add_argument("--filter-mode", choices=["global", "filtered", "auto"], default="global", help="Technology filtering mode")
    parser.add_argument("--split", choices=["all", "dev", "val", "test"], default="all", help="Dataset split to evaluate")
    parser.add_argument("--rrf-k", type=int, default=60, help="Reciprocal Rank Fusion k constant")
    parser.add_argument("--compare", default=None, help="Optional baseline results JSON for delta comparison")
    args = parser.parse_args()

    run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        top_k=args.top_k,
        min_score=args.min_score,
        retrieval_backend=args.backend,
        filter_mode=args.filter_mode,
        split=args.split,
        rrf_k=args.rrf_k,
        compare_path=args.compare,
    )
