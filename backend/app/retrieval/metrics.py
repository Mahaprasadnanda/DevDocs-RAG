"""
Mathematically rigorous retrieval and out-of-domain (OOD) evaluation metrics.

Provides document-level metrics (Recall@K, HitRate@K, Precision@K, MRR, nDCG@K),
ground-truth validation, and OOD abstention confusion-matrix metrics.
"""
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse


def normalize_url(url: Any) -> str:
    """Normalize a URL for consistent document matching."""
    if not url:
        return ""
    cleaned = str(url).strip()
    parsed = urlparse(cleaned)
    if parsed.scheme and parsed.netloc:
        netloc = parsed.netloc.lower()
        path = parsed.path.rstrip("/")
        query = f"?{parsed.query}" if parsed.query else ""
        return f"{parsed.scheme.lower()}://{netloc}{path}{query}"
    return cleaned.rstrip("/")


def build_url_to_doc_id_map(metadata_records: Sequence[Any]) -> Dict[str, Set[str]]:
    """Build a normalized source_url -> set of document_ids map from index metadata."""
    mapping: Dict[str, Set[str]] = {}
    for record in metadata_records:
        if isinstance(record, dict):
            url = record.get("source_url", "")
            doc_id = record.get("document_id", "")
        else:
            url = getattr(record, "source_url", "")
            doc_id = getattr(record, "document_id", "")
        norm = normalize_url(url)
        if norm and doc_id:
            mapping.setdefault(norm, set()).add(doc_id)
    return mapping


def deduplicate_retrieved_docs(retrieved_items: Sequence[Any]) -> List[Dict[str, Any]]:
    """
    Collapse multiple retrieved chunks from the same document_id,
    preserving rank order of first appearance (highest-scoring chunk first).
    """
    unique_docs: List[Dict[str, Any]] = []
    seen_doc_ids: Set[str] = set()

    for item in retrieved_items:
        if isinstance(item, dict):
            doc_id = item.get("document_id")
            source_url = item.get("source_url", "")
            score = item.get("score", 0.0)
            technology = item.get("technology")
        else:
            doc_id = getattr(item, "document_id", None)
            source_url = getattr(item, "source_url", "")
            score = getattr(item, "score", 0.0)
            technology = getattr(item, "technology", None)

        if not doc_id or doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)
        unique_docs.append({
            "document_id": doc_id,
            "source_url": source_url,
            "score": score,
            "technology": technology,
        })

    return unique_docs


def resolve_relevant_doc_ids(
    expected_doc_ids: Optional[Iterable[str]] = None,
    expected_urls: Optional[Iterable[str]] = None,
    url_to_doc_ids: Optional[Dict[str, Set[str]]] = None,
    relevance_grades: Optional[Dict[str, float]] = None,
) -> Tuple[Set[str], Dict[str, float], List[str]]:
    """
    Resolve the complete set of relevant document IDs R(q) and relevance grades.

    Returns:
        (relevant_doc_ids, resolved_grades, warnings)
    """
    warnings: List[str] = []
    relevant_ids: Set[str] = set()

    raw_doc_ids = list(expected_doc_ids or [])
    if len(raw_doc_ids) != len(set(raw_doc_ids)):
        warnings.append("Duplicate entries found in expected_document_ids; deduplicated.")
    for doc_id in raw_doc_ids:
        if doc_id and str(doc_id).strip():
            relevant_ids.add(str(doc_id).strip())

    raw_urls = list(expected_urls or [])
    if raw_urls and url_to_doc_ids is not None:
        for u in raw_urls:
            norm_u = normalize_url(u)
            if not norm_u:
                continue
            matched = url_to_doc_ids.get(norm_u)
            if matched:
                relevant_ids.update(matched)
            else:
                warnings.append(f"Expected URL not found in index metadata: {u}")

    resolved_grades: Dict[str, float] = {}
    if relevance_grades:
        for k, v in relevance_grades.items():
            if k in relevant_ids and float(v) > 0:
                resolved_grades[k] = float(v)
    for doc_id in relevant_ids:
        if doc_id not in resolved_grades:
            resolved_grades[doc_id] = 1.0

    return relevant_ids, resolved_grades, warnings


def compute_recall_at_k(relevant_ids: Set[str], retrieved_doc_ids: Sequence[str], k: int) -> float:
    """
    Document-level Recall@K(q) = |R(q) ∩ Dk(q)| / |R(q)|.
    Returns 0.0 if R(q) is empty or k <= 0.
    """
    if not relevant_ids or k <= 0:
        return 0.0
    dk = set(retrieved_doc_ids[:k])
    return len(relevant_ids.intersection(dk)) / len(relevant_ids)


def compute_hit_rate_at_k(relevant_ids: Set[str], retrieved_doc_ids: Sequence[str], k: int) -> float:
    """
    HitRate@K(q) = 1.0 if |R(q) ∩ Dk(q)| > 0 else 0.0.
    """
    if not relevant_ids or k <= 0:
        return 0.0
    dk = set(retrieved_doc_ids[:k])
    return 1.0 if len(relevant_ids.intersection(dk)) > 0 else 0.0


def compute_precision_at_k(
    relevant_ids: Set[str],
    retrieved_doc_ids: Sequence[str],
    k: int,
    normalize_by_retrieved: bool = False,
) -> float:
    """
    Precision@K(q) = |R(q) ∩ Dk(q)| / denom.
    Standard fixed-K denominator uses denom = k.
    If normalize_by_retrieved=True, uses denom = min(k, len(retrieved_doc_ids)).
    """
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k_docs = list(retrieved_doc_ids[:k])
    if normalize_by_retrieved:
        denom = len(top_k_docs)
        if denom == 0:
            return 0.0
    else:
        denom = k
    hits = len(relevant_ids.intersection(set(top_k_docs)))
    return hits / denom


def compute_reciprocal_rank(
    relevant_ids: Set[str], retrieved_doc_ids: Sequence[str]
) -> Tuple[float, Optional[int]]:
    """
    Reciprocal Rank RR(q) = 1 / rank of first relevant retrieved document, else 0.0.
    Returns (reciprocal_rank, 1_based_rank_or_None).
    """
    if not relevant_ids:
        return 0.0, None
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / idx, idx
    return 0.0, None


def compute_ndcg_at_k(
    relevance_grades: Dict[str, float], retrieved_doc_ids: Sequence[str], k: int
) -> float:
    """
    Normalized Discounted Cumulative Gain (nDCG@K) using exponential gain (2^rel - 1).
    Works identically for binary ({0, 1}) and graded relevance annotations.
    """
    if k <= 0 or not relevance_grades:
        return 0.0

    positive_grades = sorted((float(g) for g in relevance_grades.values() if g > 0), reverse=True)
    if not positive_grades:
        return 0.0

    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        rel = float(relevance_grades.get(doc_id, 0.0))
        if rel > 0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 1)

    idcg = 0.0
    for idx, rel in enumerate(positive_grades[:k], start=1):
        idcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 1)

    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def compute_ood_metrics(
    tp: int, fp: int, tn: int, fn: int
) -> Dict[str, Any]:
    """
    Compute OOD abstention classification metrics.
    Positive class = unanswerable/OOD query correctly abstained (0 chunks retrieved).
      - TP: OOD query & abstained
      - FN: OOD query & retrieved >= 1 chunk
      - TN: In-domain query & retrieved >= 1 chunk
      - FP: In-domain query & abstained (false rejection)
    """
    ood_total = tp + fn
    in_domain_total = tn + fp
    total = ood_total + in_domain_total

    ood_tpr = (tp / ood_total) if ood_total > 0 else 0.0
    ood_fpr = (fp / in_domain_total) if in_domain_total > 0 else 0.0
    ood_precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    ood_f1 = (
        (2.0 * ood_precision * ood_tpr / (ood_precision + ood_tpr))
        if (ood_precision + ood_tpr) > 0
        else 0.0
    )
    abstention_accuracy = ((tp + tn) / total) if total > 0 else 0.0

    return {
        "out_of_domain_total": ood_total,
        "out_of_domain_abstained": tp,
        "in_domain_total": in_domain_total,
        "in_domain_false_rejections": fp,
        "ood_true_positive_rate": round(ood_tpr, 4),
        "ood_false_positive_rate": round(ood_fpr, 4),
        "in_domain_false_rejection_rate": round(ood_fpr, 4),
        "ood_precision": round(ood_precision, 4),
        "ood_recall": round(ood_tpr, 4),
        "ood_f1": round(ood_f1, 4),
        "abstention_accuracy": round(abstention_accuracy, 4),
        "abstention_rate": round(ood_tpr, 4),
        "confusion_matrix": {
            "tp_ood_abstained": tp,
            "fn_ood_answered": fn,
            "tn_indomain_answered": tn,
            "fp_indomain_abstained": fp,
        },
    }


def validate_dataset_ground_truth(
    dataset: Sequence[Dict[str, Any]],
    url_to_doc_ids: Optional[Dict[str, Set[str]]] = None,
    check_splits: bool = False,
    raise_on_leakage: bool = False,
    strict: bool = False,
) -> Dict[str, Any]:
    """
    Validate ground-truth annotations and split isolation across a dataset.
    Checks duplicate query IDs, empty queries, duplicate doc IDs, missing URLs,
    OOD label consistency, split names, and cross-split document/URL leakage.
    When strict=True or raise_on_leakage=True, raises ValueError on any validation failure.
    """
    issues: List[Dict[str, Any]] = []
    valid_answerable = 0
    invalid_answerable = 0
    valid_ood = 0

    seen_query_ids: Set[str] = set()
    duplicate_query_ids: List[str] = []
    doc_splits: Dict[str, Set[str]] = {}
    url_splits: Dict[str, Set[str]] = {}
    valid_split_names = {"dev", "val", "test"}

    for item in dataset:
        qid = str(item.get("id", "<unknown>"))
        if qid in seen_query_ids:
            duplicate_query_ids.append(qid)
        seen_query_ids.add(qid)

        query_text = str(item.get("query", "") or "")
        is_answerable = bool(item.get("answerable", True))
        category = item.get("category", "")
        split_name = item.get("split")

        rel_ids, _, warnings = resolve_relevant_doc_ids(
            expected_doc_ids=item.get("expected_document_ids"),
            expected_urls=item.get("expected_urls"),
            url_to_doc_ids=url_to_doc_ids,
            relevance_grades=item.get("relevance_grades"),
        )

        if not query_text.strip():
            warnings.append("Query text is empty or whitespace.")

        if check_splits and split_name not in valid_split_names:
            warnings.append(f"Invalid split name: {split_name!r}. Expected one of {sorted(valid_split_names)}.")

        if category == "out_of_domain" and is_answerable:
            warnings.append("Category is 'out_of_domain' but answerable is True.")
        if category != "out_of_domain" and not is_answerable:
            warnings.append(f"answerable is False but category is {category!r}.")

        if is_answerable:
            if not rel_ids:
                invalid_answerable += 1
                warnings.append("Answerable query has empty resolved relevant document set R(q).")
            else:
                valid_answerable += 1
                if split_name:
                    for did in rel_ids:
                        doc_splits.setdefault(did, set()).add(str(split_name))
                    for u in item.get("expected_urls") or []:
                        norm_u = normalize_url(u)
                        if norm_u:
                            url_splits.setdefault(norm_u, set()).add(str(split_name))
        else:
            valid_ood += 1
            if rel_ids:
                warnings.append("Unanswerable (OOD) query has non-empty expected documents.")

        if warnings:
            issues.append({"id": qid, "warnings": warnings})

    leaked_docs = {d: sorted(s) for d, s in doc_splits.items() if len(s) > 1}
    leaked_urls = {u: sorted(s) for u, s in url_splits.items() if len(s) > 1}

    if (strict or raise_on_leakage) and (
        leaked_docs or leaked_urls or duplicate_query_ids or invalid_answerable > 0 or issues
    ):
        raise ValueError(
            f"Dataset integrity/leakage failure: leaked_docs={len(leaked_docs)}, "
            f"leaked_urls={len(leaked_urls)}, duplicate_query_ids={len(duplicate_query_ids)}, "
            f"invalid_answerable={invalid_answerable}, issues={len(issues)}"
        )

    return {
        "total_queries": len(dataset),
        "valid_answerable": valid_answerable,
        "invalid_answerable": invalid_answerable,
        "valid_ood": valid_ood,
        "duplicate_query_ids": duplicate_query_ids,
        "leaked_document_ids": leaked_docs,
        "leaked_urls": leaked_urls,
        "issue_count": len(issues),
        "issues": issues,
    }
