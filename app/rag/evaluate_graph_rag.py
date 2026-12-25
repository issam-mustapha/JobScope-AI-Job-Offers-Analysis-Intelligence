"""
Quantitative evaluation of GraphRAG using the original software/occupation dataset.

Expected reference dataset format:
[
  {
    "software_name": "Adobe Acrobat",
    "normalized_name": "adobe acrobat",
    "record_count": 10,
    "rdf_resources": [...],
    "occupations": ["Chief Executives", "Software Developers"]
  }
]

The loader also accepts {"records": [...]} or {"row": [...]}.

Run from the project root:
    poetry run python -m app.rag.evaluate_graph_rag

By default, the reference dataset is:
    data/corpus_B/software_occupation_ground_truth.json

Change GROUND_TRUTH_PATH below if your original dataset has another name/location.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.rag.graph_rag_retriever import GraphRAGRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GROUND_TRUTH_PATH = (
    PROJECT_ROOT / "data" / "corpus_B" / "software_occupation_ground_truth.json"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "graph_rag_evaluation"
TOP_K = 10
MAX_QUESTIONS = None  # Set an integer for a quick test, e.g. 20.


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def normalize(value: Any) -> str:
    """Normalize names for robust exact matching."""
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def load_reference_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Reference dataset not found: {path}\n"
            "Copy the complete original software/occupation JSON dataset to this "
            "location, or update GROUND_TRUTH_PATH in this file."
        )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = data.get("records", data.get("row", []))
    else:
        records = []

    if not isinstance(records, list) or not records:
        raise ValueError(
            "The reference JSON must contain a non-empty list, directly or "
            "under the 'records' or 'row' key."
        )

    valid = [
        item for item in records
        if isinstance(item, dict)
        and isinstance(item.get("software_name"), str)
        and isinstance(item.get("occupations"), list)
    ]
    if not valid:
        raise ValueError(
            "No valid records found. Each record must contain "
            "'software_name' and an 'occupations' list."
        )

    logger.info("Reference records loaded: %d", len(valid))
    logger.info(
        "Unique software names: %d",
        len({normalize(item["software_name"]) for item in valid}),
    )
    return valid


def build_ground_truth(
    records: list[dict[str, Any]],
) -> dict[str, set[str]]:
    """Build occupation -> expected software names from the original dataset."""
    truth: dict[str, set[str]] = defaultdict(set)

    for record in records:
        software = record["software_name"].strip()
        if not software:
            continue

        for occupation in record.get("occupations", []):
            if isinstance(occupation, str) and occupation.strip():
                truth[occupation.strip()].add(software)

    return dict(truth)


def extract_retrieved_software(result: Any) -> list[str]:
    """
    Extract only software names from GraphRAG output.
    RDF competency labels, parent descriptions and child descriptions are
    deliberately excluded to avoid counting taxonomy text as software.
    """
    software_keys = {
        "workplace_example",
        "software_name",
        "software_names",
    }
    found: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key in software_keys:
                    if isinstance(child, str):
                        found.append(child)
                    elif isinstance(child, list):
                        found.extend(x for x in child if isinstance(x, str))
                else:
                    walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(result)

    # Keep first occurrence and remove duplicates using normalized names.
    unique: list[str] = []
    seen: set[str] = set()
    for item in found:
        key = normalize(item)
        if key and key not in seen:
            seen.add(key)
            unique.append(item.strip())
    return unique


def precision_recall_f1(
    retrieved: list[str],
    expected: set[str],
    k: int,
) -> tuple[float, float, float, int]:
    retrieved_k = retrieved[:k]
    retrieved_norm = {normalize(item) for item in retrieved_k}
    expected_norm = {normalize(item) for item in expected}
    hits = len(retrieved_norm & expected_norm)

    precision = hits / k if k > 0 else 0.0
    recall = hits / len(expected_norm) if expected_norm else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return precision, recall, f1, hits


def reciprocal_rank(retrieved: list[str], expected: set[str]) -> float:
    expected_norm = {normalize(item) for item in expected}
    for rank, item in enumerate(retrieved, start=1):
        if normalize(item) in expected_norm:
            return 1.0 / rank
    return 0.0


def evaluate(
    retriever: GraphRAGRetriever,
    ground_truth: dict[str, set[str]],
) -> dict[str, Any]:
    occupation_names = sorted(ground_truth)
    if MAX_QUESTIONS is not None:
        occupation_names = occupation_names[:MAX_QUESTIONS]

    details: list[dict[str, Any]] = []
    total_relevant = 0
    total_retrieved = 0
    total_hits = 0
    precision_values: list[float] = []
    recall_values: list[float] = []
    f1_values: list[float] = []
    reciprocal_ranks: list[float] = []
    covered = 0

    for index, occupation in enumerate(occupation_names, start=1):
        question = f"Which software skills are associated with {occupation}?"
        logger.info("[%d/%d] %s", index, len(occupation_names), occupation)

        try:
            result = retriever.retrieve(question, top_k=TOP_K)
            retrieved = extract_retrieved_software(result)
        except Exception as exc:
            logger.exception("Retrieval failed for %s: %s", occupation, exc)
            retrieved = []

        expected = ground_truth[occupation]
        precision, recall, f1, hits = precision_recall_f1(
            retrieved, expected, TOP_K
        )
        rr = reciprocal_rank(retrieved, expected)

        if retrieved:
            covered += 1

        expected_norm = {normalize(x) for x in expected}
        retrieved_norm = {normalize(x) for x in retrieved[:TOP_K]}
        total_hits += len(expected_norm & retrieved_norm)
        total_relevant += len(expected_norm)
        total_retrieved += TOP_K

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
        reciprocal_ranks.append(rr)

        details.append(
            {
                "occupation": occupation,
                "question": question,
                "expected_count": len(expected),
                "retrieved_count": len(retrieved),
                "hits_at_k": hits,
                "precision_at_k": round(precision, 6),
                "recall_at_k": round(recall, 6),
                "f1_at_k": round(f1, 6),
                "reciprocal_rank": round(rr, 6),
                "expected_software": sorted(expected),
                "retrieved_software": retrieved[:TOP_K],
                "missed_software": sorted(
                    expected - set(retrieved)
                ),
            }
        )

    n = len(details)
    macro_precision = sum(precision_values) / n if n else 0.0
    macro_recall = sum(recall_values) / n if n else 0.0
    macro_f1 = sum(f1_values) / n if n else 0.0
    mrr = sum(reciprocal_ranks) / n if n else 0.0
    micro_precision = total_hits / total_retrieved if total_retrieved else 0.0
    micro_recall = total_hits / total_relevant if total_relevant else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )

    return {
        "configuration": {
            "top_k": TOP_K,
            "number_of_questions": n,
            "reference_dataset": str(GROUND_TRUTH_PATH),
            "evaluation_unit": "occupation",
        },
        "summary": {
            "macro_precision_at_k": round(macro_precision, 6),
            "macro_recall_at_k": round(macro_recall, 6),
            "macro_f1_at_k": round(macro_f1, 6),
            "micro_precision_at_k": round(micro_precision, 6),
            "micro_recall_at_k": round(micro_recall, 6),
            "micro_f1_at_k": round(micro_f1, 6),
            "mrr": round(mrr, 6),
            "coverage": round(covered / n, 6) if n else 0.0,
            "total_expected_software": total_relevant,
            "total_relevant_retrieved": total_hits,
            "questions_with_results": covered,
        },
        "details": details,
    }


def main() -> None:
    logger.info("Loading original reference dataset...")
    records = load_reference_dataset(GROUND_TRUTH_PATH)
    ground_truth = build_ground_truth(records)

    logger.info("Occupations in evaluation: %d", len(ground_truth))
    logger.info("Top K: %d", TOP_K)
    logger.info("Initializing GraphRAG retriever...")
    retriever = GraphRAGRetriever()

    report = evaluate(retriever, ground_truth)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "graph_rag_quantitative_evaluation.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("GRAPH RAG QUANTITATIVE EVALUATION")
    print("=" * 60)
    for metric, value in report["summary"].items():
        print(f"{metric:30s}: {value}")
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
