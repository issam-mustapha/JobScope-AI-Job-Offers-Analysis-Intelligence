
import json
import re
import logging
from pathlib import Path
from typing import Any

from app.rag.graph_retriever import GraphRetriever


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


class GraphIndexer:
    """
    Links O*NET occupation/software records to RDF competencies.

    Matching strategy:
    1. Read software names from workplace_example.
    2. Search the RDF competency graph.
    3. Keep only exact matches after normalization.
    4. Enrich each O*NET record with RDF information.
    """

    def __init__(
        self,
        software_data_path: str | Path | None = None,
        output_path: str | Path | None = None,
    ):
        project_root = Path(__file__).resolve().parents[2]

        self.software_data_path = Path(
            software_data_path
            or project_root / "data/corpus_B/software_skill.json"
        )

        self.output_path = Path(
            output_path
            or project_root / "data/processed/onet_software_skills_graph.json"
        )

        self.graph_retriever = GraphRetriever()
        self.rows: list[dict[str, Any]] = []

        # Cache avoids searching the same software name multiple times.
        self.match_cache: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize text for case-insensitive exact matching."""
        text = text.casefold().strip()
        text = re.sub(r"[\W_]+", " ", text, flags=re.UNICODE)
        return " ".join(text.split())

    def load_software_data(self) -> None:
        """Load O*NET software skill records."""
        logger.info("Loading O*NET software skills...")

        if not self.software_data_path.exists():
            raise FileNotFoundError(
                f"Software data file not found: {self.software_data_path}"
            )

        with self.software_data_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        self.rows = data.get("row", [])

        if not isinstance(self.rows, list):
            raise ValueError("Expected a list under the JSON key 'row'.")

        logger.info("Loaded %s O*NET records.", len(self.rows))

    def _extract_candidates(self, result: Any) -> list[dict[str, Any]]:
        """Support the dictionary result returned by GraphRetriever."""
        if isinstance(result, dict):
            candidates = result.get("matches", [])
        elif isinstance(result, list):
            candidates = result
        else:
            candidates = []

        return [
            item for item in candidates
            if isinstance(item, dict) and item.get("label")
        ]

    def find_exact_graph_matches(
        self,
        software_name: str,
    ) -> list[dict[str, Any]]:
        """
        Find RDF competencies whose labels exactly match a software name.

        The graph retriever performs the initial search. This method
        filters its results to prevent approximate matches.
        """
        normalized_name = self.normalize(software_name)

        if not normalized_name:
            return []

        if normalized_name in self.match_cache:
            return self.match_cache[normalized_name]

        search_result = self.graph_retriever.search_competencies(
            software_name
        )

        candidates = self._extract_candidates(search_result)

        exact_matches = [
            candidate
            for candidate in candidates
            if self.normalize(candidate["label"]) == normalized_name
        ]

        self.match_cache[normalized_name] = exact_matches

        return exact_matches

    def enrich_record(self, record: dict[str, Any]) -> dict[str, Any]:
        """Add RDF competency information to one O*NET record."""
        enriched_record = dict(record)

        software_name = str(
            record.get("workplace_example") or ""
        ).strip()

        if not software_name:
            enriched_record["graph_match_status"] = "missing_software_name"
            enriched_record["graph_competencies"] = []
            return enriched_record

        matches = self.find_exact_graph_matches(software_name)

        enriched_record["graph_match_status"] = (
            "matched" if matches else "not_found"
        )

        enriched_record["graph_competencies"] = matches

        return enriched_record

    def build_index(self) -> dict[str, Any]:
        """Build the enriched dataset and calculate matching statistics."""
        self.load_software_data()

        logger.info("Matching software names with RDF competencies...")

        enriched_records = []

        for index, record in enumerate(self.rows, start=1):
            enriched_records.append(self.enrich_record(record))

            if index % 5000 == 0:
                logger.info("Processed %s / %s records.", index, len(self.rows))

        matched_count = sum(
            record["graph_match_status"] == "matched"
            for record in enriched_records
        )

        not_found_count = sum(
            record["graph_match_status"] == "not_found"
            for record in enriched_records
        )

        missing_count = sum(
            record["graph_match_status"] == "missing_software_name"
            for record in enriched_records
        )

        result = {
            "metadata": {
                "source": self.software_data_path.name,
                "total_records": len(enriched_records),
                "matched_records": matched_count,
                "not_found_records": not_found_count,
                "missing_software_names": missing_count,
                "unique_software_names_searched": len(self.match_cache),
            },
            "records": enriched_records,
        }

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with self.output_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)

        logger.info("Graph indexing completed.")
        logger.info("Matched records: %s", matched_count)
        logger.info("Not found: %s", not_found_count)
        logger.info("Missing names: %s", missing_count)
        logger.info("Output saved to: %s", self.output_path)

        return result


if __name__ == "__main__":
    indexer = GraphIndexer()
    result = indexer.build_index()

    print("\n=== GRAPH INDEXING SUMMARY ===")
    print(json.dumps(result["metadata"], indent=2, ensure_ascii=False))

    print("\n=== SAMPLE MATCHES ===")

    samples = [
        record
        for record in result["records"]
        if record["graph_match_status"] == "matched"
    ][:3]

    for sample in samples:
        print(json.dumps(sample, indent=2, ensure_ascii=False))
