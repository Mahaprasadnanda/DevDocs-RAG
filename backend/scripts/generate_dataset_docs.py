"""Auto-generate DATASET_README.md directly from benchmark_dataset_v2.json."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

from app.retrieval.metrics import validate_dataset_ground_truth


def generate_dataset_readme(
    dataset_path: Path = backend_root / "data/eval/benchmark_dataset_v2.json",
    output_path: Path = backend_root / "data/eval/DATASET_README.md",
) -> None:
    with open(dataset_path, "r", encoding="utf-8") as f:
        ds = json.load(f)

    sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    gt = validate_dataset_ground_truth(ds, check_splits=True, raise_on_leakage=True)

    total = len(ds)
    in_domain = sum(1 for x in ds if x["answerable"])
    ood_items = [x for x in ds if not x["answerable"]]
    ood_count = len(ood_items)

    splits = Counter(x["split"] for x in ds)
    categories = Counter(x["category"] for x in ds)
    techs = Counter(x["technology"] for x in ds)
    ood_subtypes = Counter(x.get("ood_subtype", "unspecified") for x in ood_items)

    lines = [
        "# DevDocs RAG Benchmark Dataset v2 (`benchmark_dataset_v2.json`)",
        "",
        "> Auto-generated from `benchmark_dataset_v2.json` by `backend/scripts/generate_dataset_docs.py`.",
        "",
        "## 1. Overview & Integrity",
        "",
        f"- **Dataset SHA-256:** `{sha256}`",
        f"- **Total Queries:** {total} ({in_domain} answerable in-domain, {ood_count} unanswerable OOD)",
        f"- **Cross-Split Document Leakage:** {len(gt['leaked_document_ids'])} leaked `document_id`s, {len(gt['leaked_urls'])} leaked canonical URLs (strictly 1:1 document-to-split isolation verified)",
        "",
        "### Split Distribution (Document-Isolated)",
        "| Split | Queries | Share | Purpose |",
        "|---|---:|---:|---|",
        f"| `dev` | {splits.get('dev', 0)} | {splits.get('dev', 0)/total*100:.1f}% | Development & error analysis |",
        f"| `val` | {splits.get('val', 0)} | {splits.get('val', 0)/total*100:.1f}% | Threshold calibration only |",
        f"| `test` | {splits.get('test', 0)} | {splits.get('test', 0)/total*100:.1f}% | Strictly held-out final evaluation |",
        "",
        "## 2. Category Distribution",
        "| Category | Count | Share |",
        "|---|---:|---:|",
    ]
    for cat, cnt in categories.most_common():
        lines.append(f"| `{cat}` | {cnt} | {cnt/total*100:.1f}% |")

    lines.extend([
        "",
        "## 3. Technology Distribution",
        "| Technology | Count |",
        "|---|---:|",
    ])
    for tech, cnt in sorted(techs.items()):
        lines.append(f"| `{tech}` | {cnt} |")

    lines.extend([
        "",
        f"## 4. Out-of-Domain (OOD) Subtype Breakdown ({ood_count} queries)",
        "| OOD Subtype | Count |",
        "|---|---:|",
    ])
    for sub, cnt in ood_subtypes.most_common():
        lines.append(f"| `{sub}` | {cnt} |")

    lines.extend([
        "",
        "## 5. Limitations & Provenance",
        "- **Provenance:** `machine_assisted_and_verified` (`verified_against_indexed_metadata`).",
        "- **Authorship Disclosure:** Queries were authored with knowledge of the 46 indexed documentation pages rather than collected from an external production query log.",
        "- **Corpus Size:** 46 curated official pages (2,455 chunks) across 8 technologies; `related_unindexed` and `similar_terminology` OOD queries intentionally share framework vocabulary with indexed pages.",
    ])

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {output_path} (total={total}, leaked_docs={len(gt['leaked_document_ids'])}, leaked_urls={len(gt['leaked_urls'])})")


if __name__ == "__main__":
    generate_dataset_readme()
