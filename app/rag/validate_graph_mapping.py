
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "onet_software_skills_graph.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "graph_validation"
)


# ============================================================
# Utility functions
# ============================================================

def normalize_text(value: Any) -> str:
    """Normalize text for grouping software names."""
    if value is None:
        return ""

    text = str(value).casefold().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_records(file_path: Path) -> list[dict]:
    """Load enriched O*NET records from JSON."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    # Support different JSON root structures.
    if isinstance(data, list):
        records = data

    elif isinstance(data, dict):
        if isinstance(data.get("row"), list):
            records = data["row"]
        elif isinstance(data.get("records"), list):
            records = data["records"]
        else:
            raise ValueError(
                "Expected a JSON list or a root key named "
                "'row' or 'records'."
            )
    else:
        raise ValueError("Unsupported JSON structure.")

    return [
        record for record in records
        if isinstance(record, dict)
    ]


def get_software_name(record: dict) -> str:
    """Extract the software name from an O*NET record."""
    return str(record.get("workplace_example") or "").strip()


def get_graph_competencies(record: dict) -> list:
    """Extract RDF competencies associated with a record."""
    competencies = record.get("graph_competencies", [])

    if isinstance(competencies, list):
        return competencies

    return []


def get_competency_uri(competency: Any) -> str:
    """Extract the RDF resource URI."""
    if not isinstance(competency, dict):
        return ""

    return str(
        competency.get("uri")
        or competency.get("@id")
        or competency.get("id")
        or ""
    ).strip()


def get_competency_label(competency: Any) -> str:
    """Extract the competency label."""
    if not isinstance(competency, dict):
        return str(competency)

    return str(
        competency.get("label")
        or competency.get("competency_text")
        or competency.get("competencyText")
        or competency.get("name")
        or ""
    ).strip()


def get_competency_parents(competency: Any) -> list:
    """Extract parent labels from a competency."""
    if not isinstance(competency, dict):
        return []

    parents = (
        competency.get("parents")
        or competency.get("parent_labels")
        or []
    )

    if isinstance(parents, str):
        return [parents]

    if isinstance(parents, list):
        return [
            str(parent)
            for parent in parents
        ]

    return []


# ============================================================
# Validation
# ============================================================

def validate_mapping(records: list[dict]) -> dict:
    """Analyze unmatched records and multiple RDF resources."""

    unmatched_records = []
    software_groups = defaultdict(list)

    for index, record in enumerate(records):
        software_name = get_software_name(record)
        normalized_name = normalize_text(software_name)

        if not normalized_name:
            continue

        competencies = get_graph_competencies(record)

        software_groups[normalized_name].append({
            "record_index": index,
            "software_name": software_name,
            "competencies": competencies,
            "record": record
        })

        # A record is unmatched when it has no RDF competency.
        if not competencies:
            unmatched_records.append({
                "record_index": index,
                "onetsoc_code": record.get("onetsoc_code"),
                "occupation_title": record.get("title"),
                "software_name": software_name,
                "element_name": record.get("element_name"),
                "graph_match_status": record.get(
                    "graph_match_status"
                )
            })

    # --------------------------------------------------------
    # Group unmatched software names
    # --------------------------------------------------------

    unmatched_names = defaultdict(list)

    for item in unmatched_records:
        key = normalize_text(item["software_name"])
        unmatched_names[key].append(item)

    unmatched_software_names = []

    for normalized_name, items in sorted(unmatched_names.items()):
        first_name = items[0]["software_name"]

        occupations = sorted({
            item["occupation_title"]
            for item in items
            if item["occupation_title"]
        })

        unmatched_software_names.append({
            "software_name": first_name,
            "normalized_name": normalized_name,
            "record_count": len(items),
            "occupation_count": len(occupations),
            "occupations": occupations,
            "onetsoc_codes": sorted({
                item["onetsoc_code"]
                for item in items
                if item["onetsoc_code"]
            })
        })

    # --------------------------------------------------------
    # Detect multiple RDF resources for one software name
    # --------------------------------------------------------

    multiple_rdf_matches = []

    for normalized_name, items in sorted(software_groups.items()):
        resources = {}

        for item in items:
            for competency in item["competencies"]:
                uri = get_competency_uri(competency)

                # Prefer URI as the resource identity.
                # Fallback to a stable serialized representation.
                if not uri:
                    uri = json.dumps(
                        competency,
                        sort_keys=True,
                        ensure_ascii=False
                    )

                resources[uri] = {
                    "uri": get_competency_uri(competency) or None,
                    "label": get_competency_label(competency),
                    "parents": get_competency_parents(competency)
                }

        # Only report software names linked to multiple
        # distinct RDF resources.
        if len(resources) > 1:
            occupations = sorted({
                item["record"].get("title")
                for item in items
                if item["record"].get("title")
            })

            multiple_rdf_matches.append({
                "software_name": items[0]["software_name"],
                "normalized_name": normalized_name,
                "rdf_resource_count": len(resources),
                "record_count": len(items),
                "rdf_resources": list(resources.values()),
                "occupations": occupations
            })

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    total_records = len(records)
    matched_records = total_records - len(unmatched_records)

    unique_software_names = len(software_groups)
    unique_unmatched_names = len(unmatched_software_names)

    summary = {
        "source": str(INPUT_FILE),
        "total_records": total_records,
        "matched_records": matched_records,
        "unmatched_records": len(unmatched_records),
        "match_rate_percent": round(
            matched_records / total_records * 100, 2
        ) if total_records else 0,
        "unique_software_names": unique_software_names,
        "unique_unmatched_software_names": unique_unmatched_names,
        "software_names_with_multiple_rdf_resources": len(
            multiple_rdf_matches
        )
    }

    return {
        "summary": summary,
        "unmatched_records": unmatched_records,
        "unmatched_software_names": unmatched_software_names,
        "multiple_rdf_matches": multiple_rdf_matches
    }


# ============================================================
# Save reports
# ============================================================

def save_json(data: Any, output_path: Path) -> None:
    """Save a JSON report."""
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def main():
    print("=" * 60)
    print("GRAPH MAPPING VALIDATION")
    print("=" * 60)

    print(f"\nInput: {INPUT_FILE}")

    records = load_records(INPUT_FILE)

    print(f"Loaded records: {len(records)}")

    results = validate_mapping(records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_json(
        results["summary"],
        OUTPUT_DIR / "summary.json"
    )

    save_json(
        results["unmatched_records"],
        OUTPUT_DIR / "unmatched_records.json"
    )

    save_json(
        results["unmatched_software_names"],
        OUTPUT_DIR / "unmatched_software_names.json"
    )

    save_json(
        results["multiple_rdf_matches"],
        OUTPUT_DIR / "multiple_rdf_matches.json"
    )

    # --------------------------------------------------------
    # Console report
    # --------------------------------------------------------

    summary = results["summary"]

    print("\n=== VALIDATION SUMMARY ===")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n=== GENERATED REPORTS ===")
    print(f"Output directory: {OUTPUT_DIR}")

    for file_name in [
        "summary.json",
        "unmatched_records.json",
        "unmatched_software_names.json",
        "multiple_rdf_matches.json"
    ]:
        print(f"- {file_name}")

    print("\nValidation completed successfully.")


if __name__ == "__main__":
    main()
