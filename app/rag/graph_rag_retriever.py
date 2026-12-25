
import json
import re
from pathlib import Path
from typing import Any

from app.rag.graph_retriever import GraphRetriever


class GraphRAGRetriever:
    """
    GraphRAG retrieval using O*NET software skills and RDF competencies.

    Retrieval flow:
        Question
          -> Occupation matching
          -> O*NET software skills
          -> RDF competency relationships
          -> Enriched context
    """

    def __init__(
        self,
        data_path: str | Path | None = None,
        top_k_occupations: int = 5,
    ):
        project_root = Path(__file__).resolve().parents[2]

        self.data_path = (
            Path(data_path)
            if data_path
            else project_root
            / "data"
            / "processed"
            / "onet_software_skills_graph.json"
        )

        self.top_k_occupations = top_k_occupations

        self.records: list[dict[str, Any]] = []
        self.occupations: dict[str, list[dict]] = {}

        self.graph_retriever = GraphRetriever()

        self.load_data()
        self.build_occupation_index()

    # ========================================================
    # Text utilities
    # ========================================================

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize text for matching."""
        text = text.casefold()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def tokenize(text: str) -> set[str]:
        """Extract alphanumeric tokens."""
        return set(re.findall(r"[a-z0-9]+", text.casefold()))

    # ========================================================
    # Load O*NET data
    # ========================================================

    def load_data(self) -> None:
        """Load the enriched O*NET JSON file."""

        if not self.data_path.exists():
            raise FileNotFoundError(
                f"O*NET graph mapping file not found: {self.data_path}"
            )

        print("[GraphRAG] Loading O*NET mapping...")

        with self.data_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict) or not isinstance(
            data.get("records"), list
        ):
            raise ValueError(
                "Invalid JSON structure. Expected root key 'records'."
            )

        self.records = [
            record
            for record in data["records"]
            if isinstance(record, dict)
        ]

        metadata = data.get("metadata", {})

        print(f"[GraphRAG] Records loaded: {len(self.records):,}")
        print(
            f"[GraphRAG] Matched records: "
            f"{metadata.get('matched_records', 'Unknown')}"
        )

    # ========================================================
    # Occupation index
    # ========================================================

    def build_occupation_index(self) -> None:
        """Group software records by occupation."""

        print("[GraphRAG] Building occupation index...")

        for record in self.records:
            title = record.get("title", "").strip()
            code = record.get("onetsoc_code", "").strip()

            if not title:
                continue

            key = code or self.normalize(title)

            self.occupations.setdefault(key, []).append(record)

        print(
            f"[GraphRAG] Unique occupations: {len(self.occupations):,}"
        )

    # ========================================================
    # Occupation retrieval
    # ========================================================

    def search_occupations(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve occupations using lexical matching.

        Exact occupation matches are preferred.
        """

        query_normalized = self.normalize(query)

        if not query_normalized:
            return []

        query_tokens = self.tokenize(query_normalized)

        occupation_results = {}

        for key, records in self.occupations.items():
            title = records[0].get("title", "")
            normalized_title = self.normalize(title)

            title_tokens = self.tokenize(normalized_title)

            overlap = query_tokens.intersection(title_tokens)

            score = 0.0

            if normalized_title == query_normalized:
                score = 3.0

            elif query_normalized in normalized_title:
                score = 2.0

            elif normalized_title in query_normalized:
                score = 1.5

            elif overlap:
                score = len(overlap) / max(len(query_tokens), 1)

            if score > 0:
                occupation_results[key] = {
                    "onetsoc_code": records[0].get("onetsoc_code"),
                    "title": title,
                    "score": round(score, 4),
                    "records": records,
                }

        results = sorted(
            occupation_results.values(),
            key=lambda item: item["score"],
            reverse=True,
        )

        return results[:top_k or self.top_k_occupations]

    # ========================================================
    # Software extraction
    # ========================================================

    def extract_software_skills(
        self,
        occupation_records: list[dict],
    ) -> list[dict[str, Any]]:
        """Extract unique software skills and RDF competencies."""

        software_index = {}

        for record in occupation_records:
            software_name = record.get("workplace_example", "").strip()

            if not software_name:
                continue

            software_key = self.normalize(software_name)

            if software_key not in software_index:
                software_index[software_key] = {
                    "software_name": software_name,
                    "element_names": set(),
                    "hot_technology": record.get("hot_technology"),
                    "in_demand": record.get("in_demand"),
                    "graph_match_status": record.get(
                        "graph_match_status"
                    ),
                    "competencies": {},
                }

            item = software_index[software_key]

            element_name = record.get("element_name")

            if element_name:
                item["element_names"].add(element_name)

            # Collect RDF competencies using their URI.
            for competency in record.get("graph_competencies", []):
                if not isinstance(competency, dict):
                    continue

                uri = competency.get("uri")

                if not uri:
                    continue

                item["competencies"][uri] = competency

        results = []

        for item in software_index.values():
            results.append({
                "software_name": item["software_name"],
                "element_names": sorted(item["element_names"]),
                "hot_technology": item["hot_technology"],
                "in_demand": item["in_demand"],
                "graph_match_status": item["graph_match_status"],
                "competencies": list(item["competencies"].values()),
            })

        return results

    # ========================================================
    # Graph enrichment
    # ========================================================

    def enrich_with_graph(
        self,
        software_skills: list[dict],
    ) -> list[dict[str, Any]]:
        """
        Enrich O*NET software skills with RDF graph relationships.

        The exact RDF URI from the mapping is used to retrieve
        the resource from the graph.
        """

        enriched = []

        for software in software_skills:
            competencies = []

            for mapped_competency in software["competencies"]:
                uri = mapped_competency.get("uri")

                if not uri:
                    continue

                # Retrieve the exact resource from the RDF graph.
                details = self.graph_retriever._resource_details(uri)

                competencies.append(details)

            enriched.append({
                **software,
                "competencies": competencies,
            })

        return enriched

    # ========================================================
    # Main retrieval
    # ========================================================

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Retrieve occupation-related software skills and RDF context.
        """

        print(f"\n[GraphRAG] Question: {query}")

        occupations = self.search_occupations(
            query=query,
            top_k=top_k,
        )

        if not occupations:
            # Fallback: search directly for software competencies.
            graph_result = self.graph_retriever.retrieve(
                query=query,
                top_k=top_k,
            )

            return {
                "query": query,
                "retrieval_type": "direct_graph_search",
                "occupations": [],
                "software_skills": [],
                "direct_graph_matches": graph_result["matches"],
                "context": self.graph_retriever.format_context(
                    graph_result
                ),
            }

        results = []

        for occupation in occupations:
            software_skills = self.extract_software_skills(
                occupation["records"]
            )

            enriched_skills = self.enrich_with_graph(
                software_skills
            )

            results.append({
                "onetsoc_code": occupation["onetsoc_code"],
                "occupation": occupation["title"],
                "occupation_score": occupation["score"],
                "total_software_skills": len(software_skills),
                "matched_software_skills": sum(
                    1
                    for skill in enriched_skills
                    if skill["competencies"]
                ),
                "software_skills": enriched_skills,
            })

        result = {
            "query": query,
            "retrieval_type": "occupation_graph_retrieval",
            "occupations_count": len(results),
            "occupations": results,
        }

        result["context"] = self.format_context(result)

        return result

    # ========================================================
    # Context formatting
    # ========================================================

    @staticmethod
    def format_context(result: dict[str, Any]) -> str:
        """Build structured context for a future LLM."""

        sections = []

        for occupation in result.get("occupations", []):
            lines = [
                f"Occupation: {occupation['occupation']}",
                f"O*NET code: {occupation['onetsoc_code']}",
                f"Software skills: {occupation['total_software_skills']}",
                (
                    "Matched RDF skills: "
                    f"{occupation['matched_software_skills']}"
                ),
            ]

            for skill in occupation["software_skills"]:
                lines.append(
                    f"\nSoftware: {skill['software_name']}"
                )

                lines.append(
                    f"O*NET category: "
                    f"{', '.join(skill['element_names'])}"
                )

                lines.append(
                    f"Hot technology: {skill['hot_technology']}"
                )

                lines.append(
                    f"In demand: {skill['in_demand']}"
                )

                if not skill["competencies"]:
                    lines.append(
                        "RDF mapping: No matching competency found."
                    )
                    continue

                for competency in skill["competencies"]:
                    lines.append(
                        f"RDF competency: {competency['label']}"
                    )

                    lines.append(
                        f"RDF URI: {competency['uri']}"
                    )

                    if competency["parents"]:
                        parent_labels = [
                            parent["label"]
                            for parent in competency["parents"]
                        ]

                        lines.append(
                            "Parent competencies: "
                            + ", ".join(parent_labels)
                        )

                    if competency["children"]:
                        child_labels = [
                            child["label"]
                            for child in competency["children"]
                        ]

                        lines.append(
                            "Child competencies: "
                            + ", ".join(child_labels)
                        )

            sections.append("\n".join(lines))

        if not sections:
            return "No relevant occupation or competency was found."

        return "\n\n".join(sections)


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

    retriever = GraphRAGRetriever()

    questions = [
        "Which software skills are associated with Chief Executives?",
        "What software is used by Chief Executives?",
        "Which competencies are related to Adobe Acrobat?",
        "Which software skills are associated with Software Developers?",
    ]

    for question in questions:

        result = retriever.retrieve(
            query=question,
            top_k=3,
        )

        print("\n" + "=" * 70)
        print("QUESTION:", question)
        print("=" * 70)

        print("\n=== RETRIEVAL RESULTS ===")

        print(json.dumps(
            {
                key: value
                for key, value in result.items()
                if key != "context"
            },
            indent=2,
            ensure_ascii=False,
        ))

        print("\n=== CONTEXT FOR LLM ===")
        print(result["context"])
