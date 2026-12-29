"""Run full reproducible benchmark suite (legacy, val calibration, held-out test)."""
import json
import sys
from pathlib import Path

backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from scripts.evaluate_retrieval import run_evaluation


def main():
    eval_dir = backend_root / "data" / "eval"

    # 1. Corrected legacy 44-query evaluation
    legacy_res = run_evaluation(
        dataset_path="data/eval/retrieval_eval_dataset.json",
        output_path="data/eval/retrieval_eval_results.json",
        top_k=8,
        min_score=0.30,
        retrieval_backend="semantic",
        filter_mode="global",
        split="all",
        quiet=True,
    )

    # 2. Validation split (val) threshold calibration (NEVER tune on test!)
    val_calibration = []
    for thr in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        tmp_out = f"data/eval/tmp_val_{thr:.2f}.json"
        res = run_evaluation(
            dataset_path="data/eval/benchmark_dataset_v2.json",
            output_path=tmp_out,
            top_k=8,
            min_score=thr,
            retrieval_backend="semantic",
            filter_mode="global",
            split="val",
            quiet=True,
        )
        s = res["summary"]
        val_calibration.append({
            "min_score": thr,
            "recall_at_5": s["retrieval_quality"]["recall_at_5"],
            "mrr": s["retrieval_quality"]["mean_reciprocal_rank_mrr"],
            "ood_tpr": s["abstention_quality"]["ood_true_positive_rate"],
            "in_domain_frr": s["abstention_quality"]["in_domain_false_rejection_rate"],
            "ood_f1": s["abstention_quality"]["ood_f1"],
            "abstention_accuracy": s["abstention_quality"]["abstention_accuracy"],
        })
        (backend_root / tmp_out).unlink(missing_ok=True)

    # 3. Held-out test split (test) across Semantic, BM25, Hybrid
    configs = [
        ("semantic_global", "semantic", "global", 0.30),
        ("semantic_filtered", "semantic", "filtered", 0.30),
        ("semantic_auto", "semantic", "auto", 0.30),
        ("bm25_global", "bm25", "global", 0.0),
        ("bm25_filtered", "bm25", "filtered", 0.0),
        ("hybrid_global", "hybrid", "global", 0.30),
        ("hybrid_filtered", "hybrid", "filtered", 0.30),
        ("semantic_global_t045", "semantic", "global", 0.45),
        ("hybrid_global_t045", "hybrid", "global", 0.45),
    ]

    test_runs = {}
    for name, backend, fmode, min_s in configs:
        tmp_out = f"data/eval/tmp_test_{name}.json"
        res = run_evaluation(
            dataset_path="data/eval/benchmark_dataset_v2.json",
            output_path=tmp_out,
            top_k=8,
            min_score=min_s,
            retrieval_backend=backend,
            filter_mode=fmode,
            split="test",
            rrf_k=60,
            quiet=True,
        )
        test_runs[name] = res["summary"]
        (backend_root / tmp_out).unlink(missing_ok=True)

    summary_doc = {
        "legacy_corrected": legacy_res["summary"],
        "val_threshold_calibration": val_calibration,
        "held_out_test_benchmarks": test_runs,
    }
    with open(eval_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_doc, f, indent=2)

    base = test_runs["semantic_global"]
    lines = [
        "# DevDocs RAG — Retrieval & OOD Benchmark Report",
        "",
        f"- **Source Commit SHA:** `{base.get('git_commit_sha')}`",
        f"- **Working Tree Clean at Suite Start:** `{legacy_res['summary'].get('git_working_tree_clean')}`",
        f"- **Python Version:** `{base.get('python_version')}`",
        f"- **Dataset:** `benchmark_dataset_v2.json` (SHA-256: `{base.get('dataset_sha256')}`)",
        f"- **Embedding Model:** `{base['index_statistics']['model_name']}` ({base['index_statistics']['vector_dimension']}d)",
        f"- **Indexed Vectors:** {base['index_statistics']['total_vectors']}",
        "",
        "## 1. Validation Split (`val`, N=64) Threshold Calibration",
        "",
        "| Semantic `min_score` | Recall@5 | MRR | OOD TPR (Recall) | In-Domain FRR | OOD F1 | Abstention Accuracy |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in val_calibration:
        lines.append(
            f"| {row['min_score']:.2f} | {row['recall_at_5']*100:.2f}% | {row['mrr']:.4f} | "
            f"{row['ood_tpr']*100:.2f}% | {row['in_domain_frr']*100:.2f}% | {row['ood_f1']:.4f} | {row['abstention_accuracy']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Held-Out Test Split (`test`, N=133: 120 in-domain, 13 OOD) Comparison",
        "",
        "| Configuration | Semantic `min_score` | `bm25_min_score` | Recall@1 | Recall@3 | Recall@5 | HitRate@5 | Precision@5 | MRR | nDCG@5 | OOD TPR | In-Domain FRR | OOD F1 | p50 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, s in test_runs.items():
        rq = s["retrieval_quality"]
        aq = s["abstention_quality"]
        rp = s["retrieval_parameters"]
        sem_ms = f"{rp['semantic_min_score']:.2f}" if rp.get("semantic_min_score") is not None else "—"
        bm25_ms = f"{rp['bm25_min_score']:.2f}" if rp.get("bm25_min_score") is not None else "—"
        lat = s["latency_ms"]["end_to_end"]["median_p50"]
        lines.append(
            f"| `{name}` | {sem_ms} | {bm25_ms} | {rq['recall_at_1']*100:.2f}% | {rq['recall_at_3']*100:.2f}% | {rq['recall_at_5']*100:.2f}% | "
            f"{rq['hit_rate_at_5']*100:.2f}% | {rq['precision_at_5']*100:.2f}% | {rq['mean_reciprocal_rank_mrr']:.4f} | "
            f"{rq['ndcg_at_5']:.4f} | {aq['ood_true_positive_rate']*100:.2f}% | {aq['in_domain_false_rejection_rate']*100:.2f}% | {aq['ood_f1']:.4f} | {lat:.2f} |"
        )

    report_text = "\n".join(lines) + "\n"
    (eval_dir / "benchmark_report.md").write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
